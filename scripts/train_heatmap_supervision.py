"""Train-only audit/learning gate, then paired four-epoch local loss contrast."""
import argparse, hashlib, json, os, subprocess, time, traceback
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sglm.t05 import UniformB0
from sglm.t03.data import FullAffinePairs256, PresentationBatchSampler, worker_init
from sglm.t03.runner import atomic_json
from sglm.heatmap_supervision import sample_packet, read_packet, packet_losses, frozen_digest, gradient_norm, packet_statistics
from sglm.experiment_io import write_csv


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(p):
    torch.set_num_threads(4); torch.manual_seed(p['seed']); np.random.seed(p['seed'])
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    assert sha(p['checkpoint']) == p['checkpoint_sha256']
    saved = torch.load(p['checkpoint'], map_location='cpu', weights_only=False)
    models = {}
    for group in p['groups']:
        m = UniformB0(saved['config'], k=256).cuda().eval(); m.load_state_dict(saved['model'])
        m.requires_grad_(False); m.local.requires_grad_(True)
        assert sorted(n for n, t in m.named_parameters() if t.requires_grad) == sorted(p['trainable'])
        models[group] = m
    return models, saved['config']


def encode_packets(model, batch):
    args = [batch[key].cuda(non_blocking=True) for key in ['optical', 'sar_aug', 'optical_valid_mask', 'sar_aug_valid_mask']]
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        output = model(*args)
    packets = []
    for i, A in enumerate(batch['A_forward'].cuda()):
        source, centers, score = model.coarse_matches(output, i)
        packet = sample_packet(output, i, source, centers, args[2:], A)
        packet['score'] = score
        # Train-only cached token readout must exactly reproduce original inference.
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            direct = model.local(output['optical_fine'][i:i+1], output['sar_fine'][i:i+1], source, centers, args[2][i:i+1], args[3][i:i+1])
            cached = read_packet(model.local, packet)
        assert torch.equal(direct['target'], cached['target']) and torch.equal(direct['heatmap'], cached['heatmap'])
        packets.append(packet)
    return packets


def loss_for(local, packets, p, metrics=False):
    coordinate = sum(x.sum()*0 for x in local.parameters()); kl = coordinate
    statistics = dict(count=0, error_sum=0., mass_sum=0., peak_error_sum=0., entropy_sum=0.)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for packet in packets:
            pred = read_packet(local, packet)
            c, k, target = packet_losses(pred, packet, p['label']['sigma_px'])
            coordinate = coordinate + c / len(packets); kl = kl + k / len(packets)
            if metrics:
                for key, value in packet_statistics(packet, pred, target).items(): statistics[key] += value
    return coordinate, kl, statistics


def measure(local, packets, p):
    values = []; sums = dict(count=0, error_sum=0., mass_sum=0., peak_error_sum=0., entropy_sum=0.)
    with torch.no_grad():
        for start in range(0, len(packets), 4):
            c, k, s = loss_for(local, packets[start:start+4], p, metrics=True)
            values.append([float(c), float(k)])
            for key in sums: sums[key] += s[key]
    n = max(sums['count'], 1)
    return dict(coordinate_loss=float(np.mean(values, axis=0)[0]), KL=float(np.mean(values, axis=0)[1]),
                inside_count=sums['count'], mean_error_px=sums['error_sum']/n, truth3x3_mass=sums['mass_sum']/n,
                peak_error_px=sums['peak_error_sum']/n, normalized_entropy=sums['entropy_sum']/n)


def update(local, optimizer, packets, group, p, audit=False):
    optimizer.zero_grad(set_to_none=True)
    c, k, _ = loss_for(local, packets, p)
    weight = p['label']['lambda'] if group == 'coordinate_distribution' else 0.
    loss = .2 * (c + weight*k)
    assert torch.isfinite(loss)
    audit_row = {}
    if audit:
        parameters = list(local.parameters())
        audit_row = dict(weighted_coordinate_gradient_norm=gradient_norm(.2*c, parameters),
                         weighted_distribution_gradient_norm=gradient_norm(.2*p['label']['lambda']*k, parameters))
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in local.parameters())
    grad = torch.nn.utils.clip_grad_norm_(local.parameters(), p['training']['gradient_clip'], error_if_nonfinite=True)
    optimizer.step()
    return dict(coordinate_loss=float(c.detach()), KL=float(k.detach()), total=float(loss.detach()), gradient_norm=float(grad),
                temperature=float(local.log_temperature.detach().exp()), **audit_row)


def optimizers(models, p):
    return {g:torch.optim.AdamW(m.local.parameters(), lr=p['training']['lr'], weight_decay=p['training']['weight_decay']) for g,m in models.items()}


def preflight(p, root, out, run):
    if (out/'learning_gate.json').exists(): raise FileExistsError('Preserve existing learning gate')
    models, cfg = prepare(p); frozen = {g:frozen_digest(m) for g,m in models.items()}
    dsconfig = json.loads(Path('reports/t03_setup_v1/main_config.json').read_text()); dsconfig['seed'] = p['seed']
    ds = FullAffinePairs256(root, p['train_plan'], 'train', dsconfig)
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(p['seed'])).tolist()[:p['learning_check']['diagnostic_train_pairs']]
    packets = []; manifest = []; counts = dict(candidates=0, coordinate=0, distribution=0, coordinate_outside_support=0, invalid_or_unreachable=0)
    for start in range(0,len(order),4):
        indices = order[start:start+4]; items = [ds[(idx, start+j)] for j,idx in enumerate(indices)]
        batch = torch.utils.data.default_collate(items)
        packets.extend(encode_packets(models['coordinate'], batch))
        for idx, item in zip(indices, items):
            manifest.append(dict(pair_id=item['pair_id'], train_index=idx, token=item['draw_token'], augmentation_seed=item['augmentation_seed'], A_forward=item['A_forward'].tolist()))
        if len(packets)%64 == 0: print('audit training packets',len(packets),flush=True)
    for packet in packets:
        counts['candidates'] += len(packet['source']); counts['coordinate'] += int(packet['coordinate'].sum())
        counts['distribution'] += int(packet['distribution'].sum())
        counts['coordinate_outside_support'] += int((packet['coordinate'] & ~packet['distribution']).sum())
        counts['invalid_or_unreachable'] += int((~packet['distribution']).sum())
    atomic_json(out/'training_diagnostic_plan.json', dict(source='deduplicated training only', seed=p['seed'], pairs=manifest))
    atomic_json(out/'supervision_audit.json', dict(original_loss='pixel-unit per-image SmoothL1, no direct heatmap loss',
        original_fine_weight=cfg['training']['fine_loss_weight'], original_bootstrap_steps=cfg['training']['fine_gt_bootstrap_steps'],
        original_no_confidence_or_difficulty_weights=True, original_coordinate_system='xy input-pixel centers, source optical to augmented SAR via A_forward, fine stride2',
        current_trainable={g:{n:t.numel() for n,t in m.named_parameters() if t.requires_grad} for g,m in models.items()},
        counts=counts, original_window_vs_actual_support_difference_reported=True,
        sample_plan_sha256=sha(out/'training_diagnostic_plan.json'), no_validation_or_test=True,
        distribution_target=p['label'], label_source='nominal affine supervision, inherits unknown original registration residual'))
    small = packets[:p['learning_check']['fit_pairs']]
    before = measure(models['coordinate'].local, small, p); all_before = measure(models['coordinate'].local, packets, p)
    opts = optimizers(models,p); trace = []; gradient_rows = []
    for step in range(p['learning_check']['steps']):
        begin = (step*4)%len(small); batch = small[begin:begin+4]
        for group,m in models.items():
            row = update(m.local, opts[group], batch, group, p, audit=step in [0,99,399])
            trace.append(dict(step=step+1,group=group,**row))
            if step in [0,99,399]: gradient_rows.append(dict(step=step+1,group=group,**row))
    after = {g:measure(m.local,small,p) for g,m in models.items()}
    e = after['coordinate_distribution']
    passed = (e['KL'] < before['KL']-1e-6 and e['truth3x3_mass'] > before['truth3x3_mass']+1e-6 and e['coordinate_loss'] < before['coordinate_loss']-1e-6)
    assert all(frozen_digest(m)==frozen[g] for g,m in models.items())
    gradients_ok = all(r['weighted_coordinate_gradient_norm']>0 and r['weighted_distribution_gradient_norm']>0 for r in gradient_rows)
    result = dict(passed=bool(passed and gradients_ok), before=before, after=after, gradients=gradient_rows, diagnostic256_before=all_before,
                  diagnostic32_pairs=len(small), steps=p['learning_check']['steps'], frozen_states_unchanged=True,
                  direct_original_readout_bitwise_verified_on256=True, parameters_per_group=37219, trainable_per_group=513,
                  fixed_sigma_px=p['label']['sigma_px'], fixed_lambda=p['label']['lambda'], no_validation_or_test=True,
                  no_hyperparameter_retry=True, protocol_sha256=sha('configs/heatmap_supervision_v1.json'))
    write_csv(out/'learning_check_steps.csv',trace); atomic_json(out/'learning_gate.json',result)
    print(json.dumps(result,indent=2),flush=True)
    if not result['passed']: raise RuntimeError('Learning gate failed; formal training not authorized by gate. Preserve results, diagnose optimization, do not tune on validation.')


def train(p, root, out, run):
    assert json.loads((out/'learning_gate.json').read_text())['passed']
    if (run/'coordinate_last.pt').exists(): raise FileExistsError('Do not overwrite an existing formal run')
    models, cfg = prepare(p); frozen = {g:frozen_digest(m) for g,m in models.items()}; opts=optimizers(models,p)
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    atomic_json(out/'training_environment.json',dict(git_revision=revision,torch=torch.__version__,cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),physical_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        protocol_sha256=sha('configs/heatmap_supervision_v1.json'),train_plan_sha256=sha(p['train_plan']),validation_plan_sha256=sha(p['validation_plan']),
        source_sha256={f:sha(f) for f in ['sglm/heatmap_supervision.py','scripts/train_heatmap_supervision.py']}))
    dsconfig=json.loads(Path('reports/t03_setup_v1/main_config.json').read_text()); dsconfig['seed']=p['seed']
    ds=FullAffinePairs256(root,p['train_plan'],'train',dsconfig); assert len(ds)==7912
    sampler=PresentationBatchSampler(len(ds),4,p['seed'])
    loader=DataLoader(ds,batch_sampler=sampler,num_workers=4,worker_init_fn=worker_init,pin_memory=True,persistent_workers=True,generator=torch.Generator().manual_seed(p['seed']))
    begun=time.perf_counter(); rows=[]; epochs=[]; audits=[]; step=0
    for epoch in range(p['training']['epochs']):
        sampler.epoch=epoch; stream=hashlib.sha256(); counts=dict(candidates=0,coordinate=0,distribution=0,coordinate_outside_support=0); batch_rows=[]
        for batch in loader:
            for uid,seed,A in zip(batch['pair_id'],batch['augmentation_seed'],batch['A_forward']):
                stream.update(uid.encode()); stream.update(seed.encode()); stream.update(A.numpy().tobytes())
            packets=encode_packets(models['coordinate'],batch)
            count=dict(candidates=sum(len(x['source']) for x in packets),coordinate=sum(int(x['coordinate'].sum()) for x in packets),
                       distribution=sum(int(x['distribution'].sum()) for x in packets),coordinate_outside_support=sum(int((x['coordinate']&~x['distribution']).sum()) for x in packets))
            for key in counts: counts[key]+=count[key]
            step+=1; metrics={}
            for group,m in models.items():
                metrics[group]=update(m.local,opts[group],packets,group,p,audit=step in p['training']['gradient_audit_steps'])
                if step in p['training']['gradient_audit_steps']: audits.append(dict(group=group,step=step,**metrics[group]))
                row=dict(epoch=epoch+1,step=step,group=group,**metrics[group],**count); rows.append(row);batch_rows.append(row)
            if step%100==0 or step==1:
                status=dict(phase='training',epoch=epoch+1,step=step,total_updates=7912,seconds_per_update=(time.perf_counter()-begun)/step,metrics=metrics)
                atomic_json(run/'status.json',status);print(json.dumps(status),flush=True)
        assert all(frozen_digest(m)==frozen[g] for g,m in models.items())
        epochs.append(dict(epoch=epoch+1,updates=step,stream_sha256=stream.hexdigest(),**counts,
                           **{g+'_'+key:float(np.mean([r[key] for r in batch_rows if r['group']==g])) for g in p['groups'] for key in ['coordinate_loss','KL','total','gradient_norm']}))
        for group,m in models.items():
            torch.save(dict(model=m.state_dict(),optimizer=opts[group].state_dict(),epoch=epoch+1,updates=step,group=group,config=cfg,protocol=p,
                            frozen_state_sha256=frozen[group],git_revision=revision),run/(group+'_last.pt'))
        write_csv(out/'training_steps.csv',rows);write_csv(out/'training_epochs.csv',epochs);write_csv(out/'gradient_audit.csv',audits)
    assert step==7912
    result=dict(passed=True,epochs=4,updates_per_group=step,train_pairs=7912,parameters_per_group=37219,trainable_parameters_per_group=513,
                fixed_last_epoch_not_best=True,all_frozen_states_and_BN_unchanged=True,frozen_sha256=frozen,
                identical_shared_candidates_masks_stream_and_data=True,formal_reset_to_T05_after_learning_check=True,
                wall_seconds=time.perf_counter()-begun,git_revision=revision,source_sha256={x:sha(x) for x in ['sglm/heatmap_supervision.py','scripts/train_heatmap_supervision.py','configs/heatmap_supervision_v1.json']},
                no_validation_selection=True,no_test=True)
    atomic_json(out/'training_acceptance.json',result);atomic_json(run/'training_completed.json',result)
    atomic_json(run/'status.json',dict(phase='completed',step=step,epoch=4))
    print(json.dumps(result,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); ap.add_argument('--phase',choices=['preflight','train'],required=True); a=ap.parse_args()
    p=json.loads(Path('configs/heatmap_supervision_v1.json').read_text());out=Path(p['report']);out.mkdir(parents=True,exist_ok=True);run=Path(p['run']);run.mkdir(parents=True,exist_ok=True)
    try:
        if a.phase=='preflight': preflight(p,a.root,out,run)
        else: train(p,a.root,out,run)
    except Exception as e:
        atomic_json(run/'status.json',dict(phase='failed',error=repr(e),traceback=traceback.format_exc()));raise


if __name__=='__main__': main()
