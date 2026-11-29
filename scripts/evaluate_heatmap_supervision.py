"""Same frozen candidates/geometry; compare last-epoch refiners and original T05."""
import argparse, hashlib, json, os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import numpy as np
import torch
from sglm.t05 import UniformB0
from sglm.t02.data import AffinePairs256
from sglm.t03.data import FullAffinePairs256
from sglm.heatmap_supervision import frozen_digest
from sglm.heatmap_readout import describe_frozen_heatmap
from sglm.window_oracle import array_digest, sample_actual_support
from sglm.evaluation import estimate_from_correspondences, evaluate_transform, summarize_evaluations
from sglm.diagnostics import errors_summary, InferenceStateAudit
from sglm.experiment_io import write_csv
from sglm.t03.runner import atomic_json


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args()
    p=json.loads(Path('configs/heatmap_supervision_v1.json').read_text());out=Path(p['report']);run=Path(p['run'])
    assert json.loads((out/'training_acceptance.json').read_text())['passed']
    if (out/'evaluation_acceptance.json').exists(): raise FileExistsError('Preserve finished evaluation')
    torch.set_num_threads(4);torch.manual_seed(p['seed']);np.random.seed(p['seed']);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    base=torch.load(p['checkpoint'],map_location='cpu',weights_only=False);cfg=base['config']
    assert sha(p['checkpoint'])==p['checkpoint_sha256']
    model=UniformB0(cfg,k=256).cuda().eval();model.load_state_dict(base['model']);baseline_frozen=frozen_digest(model)
    locals={'T05':model.local};shas={'T05':sha(p['checkpoint'])}
    for group in p['groups']:
        checkpoint=run/(group+'_last.pt');saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert saved['epoch']==4 and saved['updates']==7912 and saved['frozen_state_sha256']==baseline_frozen and saved['protocol']==p
        other=UniformB0(cfg,k=256).cuda().eval();other.load_state_dict(saved['model']);assert frozen_digest(other)==baseline_frozen
        locals[group]=other.local;shas[group]=sha(checkpoint);del other
    audit=InferenceStateAudit(model);audit.check()
    ds=AffinePairs256(a.root,p['validation_plan'],split='val',preload=True);assert len(ds)==952
    freeze=json.loads(Path(p['evaluation']['original_cache']).read_text());rows=[];records=[];pooled={g:dict(error=[],peak_error=[],truth_mass=[],entropy=[],competing=[]) for g in locals}
    originals=json.loads(Path('reports/t05_results_v1/K256_validation.json').read_text())['pairs'];count=0
    with torch.inference_mode():
        for index,item in enumerate(ds):
            cache_info=freeze['pairs'][index];assert sha(cache_info['path'])==cache_info['sha256'];c=np.load(cache_info['path'])
            args=[item[k][None].cuda() for k in ['optical','sar_aug','optical_valid_mask','sar_aug_valid_mask']]
            predictions={};fits={}
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=model(*args);source,centers,score=model.coarse_matches(output,0)
                for group,local in locals.items():
                    predictions[group]=local(output['optical_fine'],output['sar_fine'],source,centers,args[2],args[3])
            src,ctr,conf=[x.cpu().numpy() for x in [source,centers,score]]
            assert np.array_equal(src,c['source']) and np.array_equal(ctr,c['coarse_center']) and np.array_equal(conf,c['confidence'])
            positions,valid,sv=sample_actual_support(output['optical_fine'],output['sar_fine'],source,centers,args[2],args[3],3)
            assert np.array_equal(positions.cpu().numpy(),c['window_positions']) and np.array_equal(valid.cpu().numpy(),c['window_token_valid'])
            mask=c['frozen_fit_mask'];packet_sha=array_digest(c['candidate_id'][mask],src[mask],conf[mask],mask)
            assert packet_sha==cache_info['fit_packet_sha256']
            # All learned predictions and fits use original masks/scores. No truth has entered model inference.
            targets={};heatmaps={}
            for group,pred in predictions.items():
                assert np.array_equal(pred['valid'].cpu().numpy(),c['local_valid'])
                dst=pred['target'].float().cpu().numpy();prob=pred['heatmap'].float().cpu().numpy()
                if group=='T05': assert np.array_equal(dst,c['target']) and np.array_equal(prob,c['local_heatmap'])
                assert np.isfinite(dst).all()
                targets[group]=dst[mask];heatmaps[group]=prob[mask]
                fits[group]=estimate_from_correspondences(src[mask],dst[mask],conf[mask],cfg['evaluation'],seed=p['evaluation']['seed'],include_inlier_indices=True)
            # Post-hoc only: identical actual-support hits and independent probes from original cache.
            truth=c['nominal_truth'][mask];hit=c['hit'][mask];count+=int(hit.sum());branches={}
            row=dict(pair_id=item['pair_id'],index=index,fit_candidates=int(mask.sum()),inside_count=int(hit.sum()),packet_sha256=packet_sha)
            private=dict(source=src[mask],candidate_id=c['candidate_id'][mask],confidence=conf[mask],hit=hit)
            for group in locals:
                ev=evaluate_transform(fits[group]['matrix'],c['probes'],c['probe_truth'],cfg['evaluation']['success_thresholds_px'],status=fits[group]['status'])
                peak=np.argmax(np.where(c['window_token_valid'][mask],heatmaps[group],-np.inf),axis=-1)
                d=describe_frozen_heatmap(heatmaps[group],c['window_token_valid'][mask],c['window_positions'][mask],truth,peak)
                error=np.linalg.norm(targets[group]-truth,axis=-1)
                for name,values in [('error',error),('peak_error',d['peak_GT_distance']),('truth_mass',d['truth_mass']),('entropy',d['normalized_entropy']),('competing',d['competing'])]:pooled[group][name].extend(values[hit].tolist())
                branches[group]=dict(estimation=fits[group],evaluation=ev,inside_errors=errors_summary(error[hit]),
                                     inside_truth3x3_mass=float(d['truth_mass'][hit].mean()) if hit.any() else None)
                row.update({group+'_'+key:val for key,val in dict(rmse_px=ev['rmse_px'],success3=ev['success']['3'],success5=ev['success']['5'],solved=ev['solved'],
                           inliers=fits[group]['inliers'],inside_error=branches[group]['inside_errors']['mean_px'],truth3x3_mass=branches[group]['inside_truth3x3_mass']).items()})
                private[group+'_target']=targets[group];private[group+'_heatmap']=heatmaps[group];private[group+'_error']=error
                private[group+'_truth_mass']=d['truth_mass'];private[group+'_peak_error']=d['peak_GT_distance']
            original=originals[index]
            assert branches['T05']['estimation']['matrix']==original['estimation']['matrix'] and branches['T05']['evaluation']==original['evaluation']
            records.append(dict(pair_id=item['pair_id'],index=index,branches=branches));rows.append(row)
            priv=run/'validation_predictions';priv.mkdir(exist_ok=True);np.savez_compressed(priv/f'{index:04d}.npz',**private)
            if (index+1)%100==0:print('evaluated',index+1,952,flush=True)
    state=audit.finish();assert count==45974
    summaries=[];distributions={}
    for group in locals:
        evs=[r['branches'][group]['evaluation'] for r in records];errs=[e['rmse_px'] for e in evs if e['solved']]
        hit=pooled[group];distributions[group]={name:dict(mean=float(np.mean(v)),quantiles={str(q):float(np.percentile(np.asarray(v,dtype=float),q)) for q in [0,10,25,50,75,90,95,99,100]}) for name,v in hit.items()}
        summaries.append(dict(group=group,**summarize_evaluations(evs),probe_RMSE_P90_px=float(np.percentile(errs,90)) if errs else None,
                              failures5=sum(not e['success']['5'] for e in evs),inside_mean_error_px=float(np.mean(hit['error'])),inside_median_error_px=float(np.median(hit['error'])),
                              inside_P90_error_px=float(np.percentile(hit['error'],90)),inside_truth3x3_mass=float(np.mean(hit['truth_mass'])),
                              inside_peak_within3px=float((np.array(hit['peak_error'])<3).mean()),inside_competing_fraction=float(np.mean(hit['competing']))))
    changes=[]
    for control,experiment in [('coordinate','coordinate_distribution'),('T05','coordinate'),('T05','coordinate_distribution')]:
        for threshold in ['3','5']:
            x=np.array([r['branches'][control]['evaluation']['success'][threshold] for r in records]);y=np.array([r['branches'][experiment]['evaluation']['success'][threshold] for r in records])
            changes.append(dict(control=control,experiment=experiment,threshold_px=int(threshold),failure_to_success=int((~x&y).sum()),success_to_failure=int((x&~y).sum()),
                                both_failure=int((~x&~y).sum()),both_success=int((x&y).sum()),delta_SR=float((y.sum()-x.sum())/952)))
    write_csv(out/'overall.csv',summaries);write_csv(out/'paired_changes.csv',changes);write_csv(out/'per_pair.csv',rows)
    atomic_json(out/'validation_distributions.json',distributions);atomic_json(out/'pair_results.json',records)
    # Training-source diagnostic fixed before the learning check; same image/matrix/candidates for all groups.
    plan=json.loads((out/'training_diagnostic_plan.json').read_text());dsconfig=json.loads(Path('reports/t03_setup_v1/main_config.json').read_text());dsconfig['seed']=p['seed']
    train=FullAffinePairs256(a.root,p['train_plan'],'train',dsconfig)
    from scripts.train_heatmap_supervision import encode_packets,measure
    train_packets=[]
    for start in range(0,len(plan['pairs']),4):
        items=[]
        for rec in plan['pairs'][start:start+4]:
            item=train[(rec['train_index'],rec['token'])];assert item['pair_id']==rec['pair_id'] and item['A_forward'].tolist()==rec['A_forward'];items.append(item)
        train_packets.extend(encode_packets(model,torch.utils.data.default_collate(items)))
    training_diagnostics={group:measure(local,train_packets,p) for group,local in locals.items()}
    atomic_json(out/'training_diagnostic256.json',training_diagnostics)
    acceptance=dict(passed=True,checkpoint_sha256=shas,pairs=952,fit_candidates=sum(r['fit_candidates'] for r in rows),same_support_hits=count,
                    T05_exactly_reproduced=True,candidate_ID_order_source_confidence_masks_windows_unchanged=True,
                    backbone_coarse_and_BN_unchanged=state,independent_probes=True,paired_RANSAC_seed=p['evaluation']['seed'],
                    fixed_last_epoch4=True,no_test=True,no_new_inference_module=True,summaries=summaries,paired_changes=changes,training_diagnostic256=training_diagnostics,
                    source_sha256={f:sha(f) for f in ['scripts/evaluate_heatmap_supervision.py','sglm/heatmap_supervision.py','configs/heatmap_supervision_v1.json']})
    atomic_json(out/'evaluation_acceptance.json',acceptance);print(json.dumps(acceptance,indent=2),flush=True)


if __name__=='__main__':main()
