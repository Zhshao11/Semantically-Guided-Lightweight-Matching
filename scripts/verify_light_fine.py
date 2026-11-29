"""Independent replay of fitted geometry, local support and paired data streams."""
import csv,hashlib,json
from pathlib import Path
import numpy as np,torch
from sglm.light_fine import build_fine_model
from sglm.heatmap_supervision import frozen_digest
from sglm.t03.data import permutation_for_epoch,seed_for_presentation
from sglm.t02.data import sample_transform
from sglm.evaluation import estimate_from_correspondences,evaluate_transform
from sglm.window_oracle import inside_convex_support
from sglm.t03.runner import atomic_json


def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def main():
    p=json.loads(Path('configs/light_fine_v1.json').read_text());out=Path(p['report']);run=Path(p['run'])
    result=json.loads((out/'evaluation_acceptance.json').read_text());assert result['passed']
    env=json.loads((out/'training_environment.json').read_text())
    for f,h in env['source_sha256'].items():assert sha(f)==h,f
    for f,h in result['source_sha256'].items():assert sha(f)==h,f
    base=torch.load(p['checkpoint'],map_location='cpu',weights_only=False);cfg=base['config']
    reference=build_fine_model(cfg,base['model'],'original',device='cpu');frozen=frozen_digest(reference);structures={}
    for group in p['groups']:
        path=run/(group+'_last.pt');assert sha(path)==result['checkpoint_sha256'][group]
        saved=torch.load(path,map_location='cpu',weights_only=False);assert saved['epoch']==4 and saved['updates']==7912 and saved['protocol']==p
        model=build_fine_model(cfg,saved['model'],group,device='cpu');assert frozen_digest(model)==frozen
        structures[group]=dict(parameters=sum(t.numel() for t in model.parameters()),local_parameters=sum(t.numel() for t in model.local.parameters()),
            actual_local_structure=str(model.local),local_parameter_shapes={name:list(t.shape) for name,t in model.local.named_parameters()})
    plan=json.loads(Path('reports/t03_setup_v1/full_data_plan.json').read_text());config=json.loads(Path('reports/t03_setup_v1/main_config.json').read_text());config['seed']=p['seed']
    for epoch,row in enumerate(csv.DictReader((out/'training_epochs.csv').open())):
        h=hashlib.sha256()
        for position,index in enumerate(permutation_for_epoch(7912,epoch,p['seed'])):
            uid=plan['train'][index]['pair_id'];seed=seed_for_presentation(p['seed'],uid,epoch*7912+position);A,_=sample_transform(np.random.default_rng(seed),config)
            h.update(uid.encode());h.update(str(seed).encode());h.update(np.asarray(A,np.float32).tobytes())
        assert h.hexdigest()==row['stream_sha256']
    records=json.loads((out/'pair_results.json').read_text());cache=json.loads(Path(p['evaluation']['original_cache']).read_text());hits=0;outside=0;max_residual=0.
    for index,record in enumerate(records):
        old=cache['pairs'][index];assert sha(old['path'])==old['sha256'];c=np.load(old['path']);pred=np.load(run/'validation_predictions'/f'{index:04d}.npz');mask=c['frozen_fit_mask']
        for key,expected in [('source',c['source'][mask]),('candidate_id',c['candidate_id'][mask]),('confidence',c['confidence'][mask]),('hit',c['hit'][mask])]:assert np.array_equal(pred[key],expected)
        assert record['pair_id']==old['pair_id'];hits+=int(pred['hit'].sum())
        for group in ['T05',*p['groups']]:
            fit=estimate_from_correspondences(pred['source'],pred[group+'_target'],pred['confidence'],cfg['evaluation'],seed=p['evaluation']['seed'],include_inlier_indices=True)
            ev=evaluate_transform(fit['matrix'],c['probes'],c['probe_truth'],cfg['evaluation']['success_thresholds_px'],status=fit['status'])
            assert fit==record['branches'][group]['estimation'] and ev==record['branches'][group]['evaluation']
            assert np.allclose(pred[group+'_heatmap'].sum(-1),1,atol=3e-7) and (pred[group+'_heatmap'][~c['window_token_valid'][mask]]==0).all()
        peak=pred['complete_peak_index'];offset=pred['complete_residual_xy'];max_residual=max(max_residual,float(np.max(np.abs(offset))) if len(offset) else 0.)
        positions=c['window_positions'][mask];valid=c['window_token_valid'][mask]
        assert np.all(valid[np.arange(len(peak)),peak]) and np.allclose(pred['complete_target'],positions[np.arange(len(peak)),peak]+offset,atol=2e-5)
        for xy,pos,tokens in zip(pred['complete_target'],positions,valid):outside+=int(not inside_convex_support(xy,pos[tokens],1e-5))
        if (index+1)%200==0:print('replayed',index+1,flush=True)
    assert len(records)==952 and hits==45974 and max_residual<=1+1e-6
    assert outside==0,('Final coordinates outside original valid support',outside)
    atomic_json(out/'actual_architecture.json',structures)
    result=dict(passed=True,all952_four_group_geometry_and_independent_probes_replayed=True,all_original_candidate_IDs_sources_scores_masks_retained=True,
                same_actual_support_hits=hits,all4_training_streams_independently_recomputed=True,all_encoders_coarse_and_BN_exactly_frozen=True,
                complete_max_residual_axis_px=max_residual,complete_outputs_outside_original_convex_support_tolerance1e5=outside,
                original_actual_architecture_saved=True,no_test=True,source_sha256=sha(__file__))
    atomic_json(out/'final_verification.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
