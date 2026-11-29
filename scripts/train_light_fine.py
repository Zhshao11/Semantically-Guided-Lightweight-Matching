"""Three paired four-epoch fine matchers; frozen coarse path, one coordinate loss."""
import argparse,hashlib,json,os,subprocess,time,traceback
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sglm.light_fine import build_fine_model,read_original_tokens
from sglm.heatmap_supervision import sample_packet,frozen_digest
from sglm.model import sample_windows
from sglm.t03.data import FullAffinePairs256,PresentationBatchSampler,worker_init
from sglm.t03.runner import atomic_json
from sglm.experiment_io import write_csv


def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()


@torch.no_grad()
def shared_packets(reference,batch):
    args=[batch[k].cuda(non_blocking=True) for k in ['optical','sar_aug','optical_valid_mask','sar_aug_valid_mask']]
    with torch.autocast('cuda',dtype=torch.bfloat16):output=reference(*args)
    packets=[];counts=dict(candidates=0,supervised=0)
    for i,A in enumerate(batch['A_forward'].cuda()):
        source,centers,score=reference.coarse_matches(output,i)
        label=sample_packet(output,i,source,centers,args[2:],A)
        q3,_,qv3=sample_windows(output['optical_fine'][i:i+1].float(),source.float(),1,args[2][i:i+1])
        assert torch.equal(q3[:,4],label['q'])
        simple=dict(q=label['q'][:,None],qvalid=label['safe'][:,None],k=label['k'],kvalid=label['valid'],centers=centers,delta=label['delta'])
        full=dict(simple,q=q3,qvalid=qv3)
        supervised=label['distribution'];counts['candidates']+=len(source);counts['supervised']+=int(supervised.sum())
        packets.append(dict(simple=simple,full=full,truth=label['truth'],supervised=supervised,source=source,score=score))
    return packets,counts


def losses(model,packets,group):
    loss=sum(t.sum()*0 for t in model.local.parameters());valid=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for packet in packets:
            if group=='original':prediction=read_original_tokens(model.local,packet['simple'])
            else:prediction=model.local.from_tokens(packet['full'] if group=='complete' else packet['simple'])
            assert torch.equal(prediction['valid'],packet['simple']['kvalid'].any(-1)&packet['simple']['qvalid'][:,0])
            take=packet['supervised'];valid.append(prediction['valid'])
            if take.any():loss=loss+F.smooth_l1_loss(prediction['target'][take].float(),packet['truth'][take].float())/len(packets)
    return loss,valid


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args()
    p=json.loads(Path('configs/light_fine_v1.json').read_text());out=Path(p['report']);run=Path(p['run']);out.mkdir(exist_ok=True,parents=True);run.mkdir(exist_ok=True,parents=True)
    try:
        gate=json.loads((out/'preflight.json').read_text());assert gate['passed'] and gate['resource_gate_passed']
        if (run/'original_last.pt').exists():raise FileExistsError('Preserve previous run')
        assert sha(p['checkpoint'])==p['checkpoint_sha256']
        torch.set_num_threads(4);torch.manual_seed(p['seed']);np.random.seed(p['seed']);torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
        saved=torch.load(p['checkpoint'],map_location='cpu',weights_only=False);cfg=saved['config']
        models={g:build_fine_model(cfg,saved['model'],g) for g in p['groups']};frozen={g:frozen_digest(m) for g,m in models.items()}
        assert len(set(frozen.values()))==1
        for m in models.values():m.requires_grad_(False);m.local.requires_grad_(True);m.eval();m.local.train()
        # Coarse extraction remains eval, but local.train enables straight-through gradients only.
        opts={g:torch.optim.AdamW(m.local.parameters(),lr=p['training']['lr'],weight_decay=p['training']['weight_decay']) for g,m in models.items()}
        dsconfig=json.loads(Path('reports/t03_setup_v1/main_config.json').read_text());dsconfig['seed']=p['seed']
        ds=FullAffinePairs256(a.root,'reports/t03_setup_v1/full_data_plan.json','train',dsconfig);assert len(ds)==7912
        sampler=PresentationBatchSampler(len(ds),4,p['seed']);loader=DataLoader(ds,batch_sampler=sampler,num_workers=4,worker_init_fn=worker_init,pin_memory=True,
            persistent_workers=True,generator=torch.Generator().manual_seed(p['seed']))
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        source_files=['sglm/light_fine.py','scripts/train_light_fine.py','configs/light_fine_v1.json','sglm/heatmap_supervision.py','sglm/t05.py']
        atomic_json(out/'training_environment.json',dict(git_revision=revision,source_sha256={f:sha(f) for f in source_files},torch=torch.__version__,cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(),physical_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            parameters={g:sum(t.numel() for t in m.parameters()) for g,m in models.items()},trainable_parameters={g:sum(t.numel() for t in m.local.parameters()) for g,m in models.items()}))
        begun=time.perf_counter();rows=[];epochs=[];audits=[];step=0
        for epoch in range(4):
            sampler.epoch=epoch;stream=hashlib.sha256();epoch_rows=[];total_candidates=0;total_supervised=0
            for batch in loader:
                for uid,seed,A in zip(batch['pair_id'],batch['augmentation_seed'],batch['A_forward']):stream.update(uid.encode());stream.update(seed.encode());stream.update(A.numpy().tobytes())
                packets,counts=shared_packets(models['original'],batch);total_candidates+=counts['candidates'];total_supervised+=counts['supervised'];step+=1
                metrics={};valid_reference=None
                for group,m in models.items():
                    opts[group].zero_grad(set_to_none=True);loss,valid=losses(m,packets,group)
                    if valid_reference is None:valid_reference=valid
                    else:assert all(torch.equal(x,y) for x,y in zip(valid_reference,valid))
                    weighted=.2*loss;assert torch.isfinite(weighted);weighted.backward()
                    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.local.parameters())
                    if step in p['training']['gradient_audit_steps']:
                        row=dict(group=group,step=step)
                        for name,t in m.local.named_parameters():row[name+'_gradient_L2']=float(torch.linalg.vector_norm(t.grad.float()))
                        audits.append(row)
                    grad=torch.nn.utils.clip_grad_norm_(m.local.parameters(),5,error_if_nonfinite=True);opts[group].step()
                    metrics[group]=dict(loss=float(loss.detach()),gradient_norm=float(grad),temperature=float(m.local.log_temperature.detach().exp()))
                    row=dict(epoch=epoch+1,step=step,group=group,**metrics[group],**counts);rows.append(row);epoch_rows.append(row)
                if step==1 or step%100==0:
                    status=dict(phase='training',epoch=epoch+1,step=step,total_updates=7912,seconds_per_update=(time.perf_counter()-begun)/step,metrics=metrics)
                    atomic_json(run/'status.json',status);print(json.dumps(status),flush=True)
            assert all(frozen_digest(m)==frozen[g] for g,m in models.items())
            epochs.append(dict(epoch=epoch+1,step=step,stream_sha256=stream.hexdigest(),candidates=total_candidates,supervised=total_supervised,
                               **{g+'_loss':float(np.mean([r['loss'] for r in epoch_rows if r['group']==g])) for g in p['groups']}))
            for group,m in models.items():torch.save(dict(model=m.state_dict(),optimizer=opts[group].state_dict(),group=group,epoch=epoch+1,updates=step,config=cfg,protocol=p,
                frozen_state_sha256=frozen[group],git_revision=revision),run/(group+'_last.pt'))
            write_csv(out/'training_steps.csv',rows);write_csv(out/'training_epochs.csv',epochs)
            # Heterogeneous module sets need a shared union schema for the audit CSV.
            keys=list(dict.fromkeys(k for r in audits for k in r));write_csv(out/'gradient_audit.csv',[{k:r.get(k) for k in keys} for r in audits])
        assert step==7912
        acceptance=dict(passed=True,epochs=4,updates_per_group=step,train_pairs=7912,same_candidates_windows_supervision_and_augmentation_stream=True,
                        all_encoder_coarse_and_BN_frozen=True,frozen_sha256=frozen,fixed_last_epoch4=True,wall_seconds=time.perf_counter()-begun,
                        source_sha256={f:sha(f) for f in source_files},git_revision=revision,no_test=True)
        atomic_json(out/'training_acceptance.json',acceptance);atomic_json(run/'status.json',dict(phase='completed',step=step,epoch=4));print(json.dumps(acceptance,indent=2),flush=True)
    except Exception as e:atomic_json(run/'status.json',dict(phase='failed',error=repr(e),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
