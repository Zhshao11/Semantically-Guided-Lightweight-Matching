"""Replay all fitted transforms independently from private prediction arrays."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from sglm.t05 import UniformB0
from sglm.heatmap_supervision import frozen_digest
from sglm.t03.data import permutation_for_epoch,seed_for_presentation
from sglm.t02.data import sample_transform
from sglm.evaluation import estimate_from_correspondences,evaluate_transform
from sglm.t03.runner import atomic_json


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=json.loads(Path('configs/heatmap_supervision_v1.json').read_text());out=Path(p['report']);run=Path(p['run'])
    result=json.loads((out/'evaluation_acceptance.json').read_text());assert result['passed']
    env=json.loads((out/'training_environment.json').read_text());assert sha('configs/heatmap_supervision_v1.json')==env['protocol_sha256']
    for f,h in env['source_sha256'].items():assert sha(f)==h,f
    for f,h in result['source_sha256'].items():assert sha(f)==h,f
    assert sha(p['checkpoint'])==p['checkpoint_sha256']
    saved=torch.load(p['checkpoint'],map_location='cpu',weights_only=False);cfg=saved['config'];base=UniformB0(cfg,k=256);base.load_state_dict(saved['model']);h=frozen_digest(base)
    parameter_changes={}
    for g in p['groups']:
        checkpoint=run/(g+'_last.pt');assert sha(checkpoint)==result['checkpoint_sha256'][g]
        state=torch.load(checkpoint,map_location='cpu',weights_only=False);m=UniformB0(cfg,k=256);m.load_state_dict(state['model'])
        assert state['epoch']==4 and state['updates']==7912 and state['protocol']==p and frozen_digest(m)==h
        changed=[key for key,t in m.state_dict().items() if not torch.equal(t,base.state_dict()[key])]
        assert sorted(changed)==sorted(p['trainable'])
        assert set(m.state_dict())==set(base.state_dict()) and sum(x.numel() for x in m.parameters())==37219
        parameter_changes[g]={key:dict(delta_L2=float(torch.linalg.vector_norm(m.state_dict()[key]-base.state_dict()[key])),
                                      initial_L2=float(torch.linalg.vector_norm(base.state_dict()[key])),final_L2=float(torch.linalg.vector_norm(m.state_dict()[key]))) for key in changed}
    # Independently reconstruct the entire training sample/affine stream, no pixels or validation.
    plan=json.loads(Path(p['train_plan']).read_text());dsconfig=json.loads(Path('reports/t03_setup_v1/main_config.json').read_text());dsconfig['seed']=p['seed']
    import csv
    epochs=list(csv.DictReader((out/'training_epochs.csv').open()))
    for epoch,row in enumerate(epochs):
        digest=hashlib.sha256()
        for position,index in enumerate(permutation_for_epoch(7912,epoch,p['seed'])):
            uid=plan['train'][index]['pair_id'];token=epoch*7912+position;seed=seed_for_presentation(p['seed'],uid,token)
            A,_=sample_transform(np.random.default_rng(seed),dsconfig)
            digest.update(uid.encode());digest.update(str(seed).encode());digest.update(np.asarray(A,np.float32).tobytes())
        assert digest.hexdigest()==row['stream_sha256'],epoch
    frozen=json.loads(Path(p['evaluation']['original_cache']).read_text());records=json.loads((out/'pair_results.json').read_text());hits=0
    for index,rec in enumerate(records):
        source=frozen['pairs'][index];assert sha(source['path'])==source['sha256'];original=np.load(source['path']);c=np.load(run/'validation_predictions'/f'{index:04d}.npz')
        mask=original['frozen_fit_mask'];assert rec['pair_id']==source['pair_id']
        for key,expected in [('source',original['source'][mask]),('candidate_id',original['candidate_id'][mask]),('confidence',original['confidence'][mask]),('hit',original['hit'][mask])]:assert np.array_equal(c[key],expected)
        hits+=int(c['hit'].sum())
        for g in ['T05',*p['groups']]:
            fit=estimate_from_correspondences(c['source'],c[g+'_target'],c['confidence'],cfg['evaluation'],seed=p['evaluation']['seed'],include_inlier_indices=True)
            ev=evaluate_transform(fit['matrix'],original['probes'],original['probe_truth'],cfg['evaluation']['success_thresholds_px'],status=fit['status'])
            assert fit==rec['branches'][g]['estimation'] and ev==rec['branches'][g]['evaluation']
            assert np.allclose(c[g+'_heatmap'].sum(-1),1,atol=3e-7)
            assert (c[g+'_heatmap'][~original['window_token_valid'][mask]]==0).all()
        if (index+1)%200==0:print('replayed',index+1,flush=True)
    assert len(records)==952 and hits==45974
    final=dict(passed=True,all952_three_branch_fits_and_probes_replayed=True,same45974_support_hits=True,
               all_original_candidate_IDs_sources_scores_masks_retained=True,no_added_inference_parameters=True,
               both_last_checkpoints_only_original_local_parameters_changed=True,all4_training_streams_independently_recomputed=True,
               actual_parameter_changes=parameter_changes,
               train_source_and_protocol_SHA_verified=True,no_test=True,source_sha256=sha(__file__))
    atomic_json(out/'final_verification.json',final);print(json.dumps(final,indent=2),flush=True)


if __name__=='__main__':main()
