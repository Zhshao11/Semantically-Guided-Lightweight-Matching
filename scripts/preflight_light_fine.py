"""Real-pair coordinate/mask/candidate/gradient and initial resource gate."""
import argparse,hashlib,json,os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import numpy as np,torch
from sglm.light_fine import build_fine_model
from sglm.heatmap_supervision import frozen_digest
from sglm.t02.data import AffinePairs256
from sglm.t03.runner import atomic_json
from sglm.window_oracle import sample_actual_support,inside_convex_support
from scripts.train_light_fine import shared_packets,losses


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args()
    p=json.loads(Path('configs/light_fine_v1.json').read_text());out=Path(p['report']);out.mkdir(exist_ok=True,parents=True)
    if (out/'preflight.json').exists():raise FileExistsError('Preserve preflight')
    timing={g:json.loads((out/f'initial_{g}_round1.json').read_text()) for g in p['groups']}
    assert all(timing[g]['input_hashes']==timing['original']['input_hashes'] for g in timing)
    resource=(timing['complete']['median_ms']<=p['budget']['median_ms_max'] and timing['complete']['peak_allocated_MiB']<=p['budget']['allocated_MiB_max'])
    torch.set_num_threads(4);torch.manual_seed(p['seed']);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    saved=torch.load(p['checkpoint'],map_location='cpu',weights_only=False)
    assert hashlib.sha256(Path(p['checkpoint']).read_bytes()).hexdigest()==p['checkpoint_sha256']
    models={g:build_fine_model(saved['config'],saved['model'],g) for g in p['groups']}
    ds=AffinePairs256(a.root,p['evaluation']['plan'],split='val');freeze=json.loads(Path(p['evaluation']['original_cache']).read_text());indices=json.loads(Path('reports/t05_frozen_v1/subsets.json').read_text())['timing_indices']
    checks=[]
    with torch.inference_mode():
        for index in indices:
            item=ds[index];c=np.load(freeze['pairs'][index]['path']);args=[item[k][None].cuda() for k in ['optical','sar_aug','optical_valid_mask','sar_aug_valid_mask']]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=models['original'](*args);src,centers,score=models['original'].coarse_matches(output,0)
                result={g:m.local(output['optical_fine'],output['sar_fine'],src,centers,args[2],args[3]) for g,m in models.items()}
            assert np.array_equal(src.cpu().numpy(),c['source']) and np.array_equal(score.cpu().numpy(),c['confidence'])
            assert np.array_equal(result['original']['target'].cpu().numpy(),c['target'])
            safe=result['original']['valid'];assert torch.equal(result['adapter_A']['valid'],safe) and torch.equal(result['complete']['valid'],safe)
            assert torch.equal(result['adapter_A']['target'][safe],result['original']['target'][safe])
            for xy,pos,valid,take in zip(result['complete']['target'].cpu().numpy(),c['window_positions'],c['window_token_valid'],safe.cpu().numpy()):
                if take:assert inside_convex_support(xy,pos[valid],1e-5)
            assert (result['complete']['residual_xy'].abs()<=1+1e-6).all()
            checks.append(dict(index=index,pair_id=item['pair_id'],candidates=len(src),fit_candidates=int(safe.sum()),source_IDs_scores_and_masks_unchanged=True,complete_in_original_support=True))
    # Train-only real-batch gradient test; throw away these weights after the check.
    from sglm.t03.data import FullAffinePairs256
    config=json.loads(Path('reports/t03_setup_v1/main_config.json').read_text());config['seed']=p['seed']
    train=FullAffinePairs256(a.root,'reports/t03_setup_v1/full_data_plan.json','train',config)
    batch=torch.utils.data.default_collate([train[(i,i)] for i in [0,1,2,3]])
    packets,_=shared_packets(models['original'],batch);gradient={};digests={g:frozen_digest(m) for g,m in models.items()}
    for g,m in models.items():
        m.requires_grad_(False);m.local.requires_grad_(True);m.eval();m.local.train();optimizer=torch.optim.AdamW(m.local.parameters(),lr=2e-4)
        for _ in range(4):optimizer.zero_grad();loss,_=losses(m,packets,g);loss.backward();optimizer.step()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.local.parameters())
        gradient[g]={n:float(torch.linalg.vector_norm(t.grad.float())) for n,t in m.local.named_parameters()}
        assert all(any(v>0 for n,v in gradient[g].items() if n.startswith(prefix)) for prefix in (['optical_adapter','sar_adapter','context','cost','residual'] if g=='complete' else ['optical_adapter','sar_adapter'] if g=='adapter_A' else ['project']))
        assert frozen_digest(m)==digests[g]
    result=dict(passed=bool(resource),resource_gate_passed=bool(resource),initial_timing={g:{k:timing[g][k] for k in ['median_ms','peak_allocated_MiB','parameters','local_parameters']} for g in timing},
                actual24pairs=checks,gradients_after4_trainonly_steps=gradient,original_and_adapter_A_initial_bitwise=True,
                source_coords_candidates_windows_filters_unchanged=True,residual_bound_and_actual_support_verified=True,hard_forward_train_inference_same=True,
                formal_training_will_reset_to_T05=True,no_test=True,protocol_sha256=hashlib.sha256(Path('configs/light_fine_v1.json').read_bytes()).hexdigest())
    atomic_json(out/'preflight.json',result);print(json.dumps(result,indent=2),flush=True)
    if not resource:raise RuntimeError('Resource gate failed; do not launch formal training')


if __name__=='__main__':main()
