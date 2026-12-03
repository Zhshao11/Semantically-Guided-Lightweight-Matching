"""Offline fixed prediction reuse: paper formulas vs official zero-shot scoring."""
import argparse,ast,hashlib,importlib.util,json,os,time
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sglm.fhreg_metric_rules import evaluate_metric_rules,aggregate_metric_rules,released_cleaned_metric
from sglm.evaluation import evaluate_transform,summarize_evaluations
from sglm.experiment_io import write_csv

PROTOCOL=None
SOURCE=None
RESULTS=None
OFFICIAL_FSC=None
OFFICIAL_CLEAN=None


def sha(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def setup_worker(p,source,results):
    global PROTOCOL,SOURCE,RESULTS,OFFICIAL_FSC,OFFICIAL_CLEAN
    PROTOCOL=p;SOURCE=source;RESULTS=results
    path=Path(p['official_root'])/'utils/fsc.py'
    spec=importlib.util.spec_from_file_location('fhreg_published_fsc',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    OFFICIAL_FSC=module.FSC
    # Execute the unchanged published metric function in an isolated NumPy namespace,
    # avoiding unrelated plot/torch imports from its enclosing release module.
    tree=ast.parse((Path(p['official_root'])/'utils/rs_metrics.py').read_text())
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='compute_rmse_and_inliers')
    ns={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),'published_rs_metrics.py','exec'),ns)
    OFFICIAL_CLEAN=ns['compute_rmse_and_inliers']


def task(index):
    p=PROTOCOL;item=SOURCE['pairs'][index];assert sha(item['path'])==item['sha256']
    original=np.load(item['path']);cache=np.load(Path(p['prediction_source'])/f'{index:04d}.npz')
    source=cache['source'];mask=original['frozen_fit_mask'];A=original['A_forward'];H=np.eye(3);H[:2]=A
    assert np.array_equal(source,original['source'][mask]) and np.array_equal(cache['candidate_id'],original['candidate_id'][mask])
    reference=RESULTS[index];assert reference['pair_id']==item['pair_id']
    rows=[];private={};begun=time.perf_counter();parity_calls=0
    for group in p['groups']:
        target=cache[group+'_target'];assert len(target)==len(source)
        old=reference['branches'][group];indices=np.asarray(old['estimation']['inlier_indices'],int)
        stages=[('original_affine_RANSAC_inliers',source[indices],target[indices],old['estimation']['matrix'],old['estimation']['success'],'')]
        reason='';fsc_src=np.empty((0,2));fsc_dst=np.empty((0,2));matrix=None;ok=False
        if len(source)>=3:
            try:
                fitted=OFFICIAL_FSC(source,target,'affine',3,'Point')
                if len(fitted)==4:
                    matrix,_,fsc_src,fsc_dst=fitted
                    ok=matrix is not None and np.isfinite(matrix).all() and len(fsc_src)>=3 and np.isfinite(fsc_src).all() and np.isfinite(fsc_dst).all()
                    if not ok:reason='invalid_matrix_or_insufficient_FSC_matches'
                else:reason='official_FSC_short_failure_return'
            except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:reason=type(exc).__name__+':'+str(exc)
        else:reason='raw_matches_less_than3'
        if not ok:matrix=None;fsc_src=np.empty((0,2));fsc_dst=np.empty((0,2))
        stages.append(('official_FSC_affine3',fsc_src,fsc_dst,matrix,ok,reason))
        for stage,output_src,output_dst,matrix,ok,reason in stages:
            # GT is used only after postprocessing. FSC received predicted coordinates only.
            metrics=evaluate_metric_rules(source,target,output_src,output_dst,H,ok)
            published=OFFICIAL_CLEAN(H,output_src,output_dst,5)
            reproduced=released_cleaned_metric(output_src,output_dst,H)
            assert published[0]==reproduced['rmse_px'] and len(published[1])==reproduced['correct_unique_target_count']
            initial=OFFICIAL_CLEAN(H,source,target,5)
            assert len(initial[1])==metrics['raw_correct_unique_target_count'];parity_calls+=2
            if ok:assert metrics['released_success3']==(metrics['released_correct_count']>=3)
            ev=evaluate_transform(matrix,original['probes'],original['probe_truth'],[1,3,5],status='postprocess_failed' if not ok else 'estimated')
            if stage=='original_affine_RANSAC_inliers':assert ev==old['evaluation']
            rows.append(dict(pair_id=item['pair_id'],index=index,group=group,stage=stage,**metrics,
                independent_probe_RMSE_px=ev['rmse_px'],independent_probe_solved=ev['solved'],independent_probe_SR3=ev['success']['3'],independent_probe_SR5=ev['success']['5'],
                failure_reason=reason,matrix=None if matrix is None else np.asarray(matrix).tolist()))
        private[group+'_FSC_source']=fsc_src;private[group+'_FSC_target']=fsc_dst
    private.update(source=source,candidate_id=cache['candidate_id'])
    file=Path(p['private'])/'FSC_outputs'/f'{index:04d}.npz';file.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(file,**private)
    return dict(index=index,rows=rows,seconds=time.perf_counter()-begun,prediction_sha256=sha(Path(p['prediction_source'])/f'{index:04d}.npz'),official_clean_parity_calls=parity_calls)


def main():
    p=json.loads(Path('configs/fhreg_metric_recheck_v1.json').read_text());out=Path(p['output']);out.mkdir(exist_ok=True,parents=True);private=Path(p['private']);private.mkdir(exist_ok=True,parents=True)
    if (out/'acceptance.json').exists():raise FileExistsError('Preserve completed metric recheck')
    source=json.loads(Path(p['source']).read_text());assert source['passed'] and len(source['pairs'])==952
    results=json.loads(Path(p['prediction_results']).read_text());accepted=json.loads(Path(p['prediction_acceptance']).read_text());assert accepted['passed']
    for file,digest in accepted['source_sha256'].items():assert sha(file)==digest,file
    paths=['configs/fhreg_metric_recheck_v1.json','sglm/fhreg_metric_rules.py','scripts/recheck_fhreg_metric_rules.py',p['source'],p['prediction_acceptance'],p['prediction_results'],
           str(Path(p['official_root'])/'utils/fsc.py'),str(Path(p['official_root'])/'utils/rs_metrics.py'),str(Path(p['official_root'])/'zero_shot_msaw_os.py')]
    freeze=dict(protocol=p,input_sha256={f:sha(f) for f in paths},original_checkpoint_sha256=source['protocol']['checkpoint_sha256'],model_checkpoint_sha256=accepted['checkpoint_sha256'],numpy=np.__version__)
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2));rows=[];manifest=[];begin=time.perf_counter()
    with ProcessPoolExecutor(max_workers=p['workers'],initializer=setup_worker,initargs=(p,source,results)) as pool:
        for packet in pool.map(task,range(952),chunksize=1):
            rows.extend(packet.pop('rows'));manifest.append(packet)
            if len(manifest)%50==0:
                status=dict(done_pairs=len(manifest),pairs=952,seconds=time.perf_counter()-begin)
                (private/'status.json').write_text(json.dumps(status));print(json.dumps(status),flush=True)
    summaries=[]
    for group in p['groups']:
        for stage in p['stages']:
            selected=[r for r in rows if r['group']==group and r['stage']==stage];assert len(selected)==952
            summary=aggregate_metric_rules(selected)
            probes=[r['independent_probe_RMSE_px'] for r in selected if r['independent_probe_solved']]
            summary.update(group=group,stage=stage,independent_probe_SR3=float(np.mean([r['independent_probe_SR3'] for r in selected])),independent_probe_SR5=float(np.mean([r['independent_probe_SR5'] for r in selected])),
                independent_probe_solver_failures=sum(not r['independent_probe_solved'] for r in selected),independent_probe_RMSE_median_px=float(np.median(probes)) if probes else None,
                independent_probe_RMSE_P90_px=float(np.percentile(probes,90)) if probes else None)
            summaries.append(summary)
    write_csv(out/'summary.csv',summaries);write_csv(out/'per_pair.csv',[{k:v for k,v in r.items() if k!='matrix'} for r in rows])
    (out/'pair_results.json').write_text(json.dumps(rows,indent=2));(out/'prediction_manifest.json').write_text(json.dumps(manifest,indent=2))
    acceptance=dict(passed=True,pairs=952,groups=p['groups'],same_prediction_candidates_IDs_sources_targets=True,unmodified_official_FSC=True,
        official_clean_function_parity_calls=sum(x['official_clean_parity_calls'] for x in manifest),GT_never_enters_FSC=True,
        published_SR3_equals_atleast3_GTclean_matches_checked=True,original_RANSAC_independent_probe_results_exactly_reproduced=True,
        paper_SR_reported_only_as_labeled_assumption=True,no_test=True,no_training=True,no_network=True,
        wall_seconds=time.perf_counter()-begin,summaries=summaries,freeze_sha256=sha(out/'freeze.json'))
    (out/'acceptance.json').write_text(json.dumps(acceptance,indent=2));print(json.dumps(acceptance,indent=2),flush=True)


if __name__=='__main__':main()
