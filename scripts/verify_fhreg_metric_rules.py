"""Independently recompute summary arithmetic and validate FSC point provenance."""
import hashlib,json
from pathlib import Path
import numpy as np


def sha(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def main():
    p=json.loads(Path('configs/fhreg_metric_recheck_v1.json').read_text());out=Path(p['output']);freeze=json.loads((out/'freeze.json').read_text())
    for file,digest in freeze['input_sha256'].items():assert sha(file)==digest,file
    a=json.loads((out/'acceptance.json').read_text());assert a['passed']
    rows=json.loads((out/'pair_results.json').read_text());manifest=json.loads((out/'prediction_manifest.json').read_text());source=json.loads(Path(p['source']).read_text())
    assert len(manifest)==952 and len(rows)==952*4*2
    keyed={(r['index'],r['group'],r['stage']):r for r in rows};max_error=0.;correct_counts={g:0 for g in p['groups']}
    for item in manifest:
        index=item['index'];path=Path(p['prediction_source'])/f'{index:04d}.npz';assert sha(path)==item['prediction_sha256']
        original=source['pairs'][index];assert sha(original['path'])==original['sha256']
        c=np.load(original['path']);raw=np.load(path);outputs=np.load(Path(p['private'])/'FSC_outputs'/f'{index:04d}.npz')
        src=raw['source'];mask=c['frozen_fit_mask'];assert np.array_equal(outputs['source'],src) and np.array_equal(raw['candidate_id'],outputs['candidate_id'])
        H=np.eye(3);H[:2]=c['A_forward'];lookup={tuple(point):i for i,point in enumerate(src)};assert len(lookup)==len(src)
        for g in p['groups']:
            x=outputs[g+'_FSC_source'];y=outputs[g+'_FSC_target'];indices=np.array([lookup[tuple(point)] for point in x],int)
            assert np.array_equal(y,raw[g+'_target'][indices]),(index,g,'FSC changed coordinates')
            expected=(H@np.column_stack([x,np.ones(len(x))]).T).T;err=np.linalg.norm(expected[:,:2]/expected[:,2:3]-y,axis=1)
            r=keyed[index,g,'official_FSC_affine3'];correct=int((err<3).sum());assert correct==r['correct_lt3_count']
            assert correct==r['released_correct_count'] # FSC already removed duplicate targets.
            assert len(x)==r['output_matches'] and len(src)==r['raw_matches']
            assert r['released_success3']==(correct>=3);correct_counts[g]+=correct
            error=abs(float(np.minimum(err,5).dot(np.minimum(err,5)))-r['clipped_squared_error_sum']);max_error=max(error,max_error)
            assert error<1e-8
    for summary in a['summaries']:
        subset=[r for r in rows if (r['group'],r['stage'])==(summary['group'],summary['stage'])];assert len(subset)==952
        ncm=sum(r['correct_lt3_count'] for r in subset);raw=sum(r['raw_matches'] for r in subset);out_count=sum(r['output_matches'] for r in subset)
        expected={'paper_eq18_NCM':ncm/952,'paper_eq19_recall_fraction':ncm/raw,'paper_eq20_precision_fraction':ncm/out_count,
                  'paper_eq21_clipped_pooled_RMSE_px':float(np.sqrt(sum(r['clipped_squared_error_sum'] for r in subset)/out_count)),
                  'released_SR3':sum(r['released_success3'] for r in subset)/952,
                  'released_RMSE_mean_px':sum(r['released_rmse_px'] for r in subset)/952,
                  'released_NCM_mean':sum(r['released_correct_count'] for r in subset)/952,
                  'released_recall_macro':sum(r['released_recall'] for r in subset)/952,
                  'released_precision_macro':sum(r['released_precision'] for r in subset)/952,
                  'independent_probe_SR5':sum(r['independent_probe_SR5'] for r in subset)/952}
        assert all(abs(summary[k]-v)<1e-10 for k,v in expected.items())
    result=dict(passed=True,all952_prediction_and_source_hashes_checked=True,all_four_FSC_outputs_are_unmodified_subsets_of_predictions=True,
                all8_summary_rows_independently_recomputed=True,all_SR_denominators_952=True,GTclean_count_SR_equivalence_confirmed=True,
                max_independent_clipped_squared_error_difference=max_error,correct_FSC_output_totals=correct_counts,no_test=True,no_training=True,source_sha256=sha(__file__))
    (out/'final_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
