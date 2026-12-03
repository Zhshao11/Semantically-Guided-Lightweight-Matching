"""Explicit FHReg paper formulas and release-script scoring; no GT in fitting."""
import numpy as np


def errors_under_reference(source,target,matrix):
    source=np.asarray(source,np.float64).reshape(-1,2);target=np.asarray(target,np.float64).reshape(-1,2)
    if source.shape!=target.shape:raise ValueError('Unpaired correspondences')
    matrix=np.asarray(matrix,np.float64)
    if matrix.shape==(2,3):matrix=np.vstack([matrix,[0.,0.,1.]])
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all():raise ValueError('Invalid reference transform')
    xy=(matrix@np.vstack([source.T,np.ones(len(source))]));xy=xy[:2]/xy[2:3]
    return np.sqrt(np.sum((xy-target.T)**2,axis=0))


def released_cleaned_metric(source,target,matrix):
    """Same exact <3 and target uniqueness as compute_rmse_and_inliers."""
    source=np.asarray(source,np.float64).reshape(-1,2);target=np.asarray(target,np.float64).reshape(-1,2)
    good=errors_under_reference(source,target,matrix)<3
    src,dst=source[good],target[good]
    dst,indices=np.unique(dst,return_index=True,axis=0);src=src[indices]
    errors=errors_under_reference(src,dst,matrix)
    rmse=float(np.sqrt(np.sum(errors**2)/len(errors))) if len(errors)>=3 else 5.
    return dict(rmse_px=rmse,correct_unique_target_count=len(errors),success3=bool(rmse<3),
                success1=bool(rmse<1),success2=bool(rmse<2))


def evaluate_metric_rules(raw_source,raw_target,output_source,output_target,matrix,postprocess_ok=True):
    raw_error=errors_under_reference(raw_source,raw_target,matrix)
    error=errors_under_reference(output_source,output_target,matrix)
    if not np.isfinite(raw_error).all() or not np.isfinite(error).all():raise ValueError('Nonfinite prediction')
    initial=released_cleaned_metric(raw_source,raw_target,matrix)
    final=released_cleaned_metric(output_source,output_target,matrix)
    if not postprocess_ok:final=dict(rmse_px=5.,correct_unique_target_count=0,success3=False,success1=False,success2=False)
    raw_count=len(raw_error);output_count=len(error);correct=int((error<3).sum())
    clipped_sum=float(np.minimum(error,5).dot(np.minimum(error,5)))
    clipped_pair_rmse=float(np.sqrt(clipped_sum/output_count)) if output_count else None
    untruncated_pair_rmse=float(np.sqrt(np.mean(error**2))) if output_count else None
    return dict(raw_matches=raw_count,output_matches=output_count,correct_lt3_count=correct,
                raw_correct_unique_target_count=initial['correct_unique_target_count'],clipped_squared_error_sum=clipped_sum,
                clipped_correspondence_rmse_px=clipped_pair_rmse,untruncated_correspondence_rmse_px=untruncated_pair_rmse,
                paper_SR5_clipped_correspondence_assumption=bool(postprocess_ok and output_count>=3 and clipped_pair_rmse<5),
                SR5_untruncated_correspondence_supplement=bool(postprocess_ok and output_count>=3 and untruncated_pair_rmse<5),
                released_rmse_px=final['rmse_px'],released_correct_count=final['correct_unique_target_count'],
                released_success3=final['success3'],released_success1=final['success1'],released_success2=final['success2'],
                released_precision=final['correct_unique_target_count']/output_count if output_count else 0.,
                released_recall=final['correct_unique_target_count']/initial['correct_unique_target_count'] if initial['correct_unique_target_count'] else 0.,
                postprocess_ok=bool(postprocess_ok))


def aggregate_metric_rules(rows):
    if not rows:raise ValueError('No pairs; do not silently erase failures')
    count=len(rows);raw=sum(x['raw_matches'] for x in rows);output=sum(x['output_matches'] for x in rows)
    correct=sum(x['correct_lt3_count'] for x in rows);sq=sum(x['clipped_squared_error_sum'] for x in rows)
    return dict(pairs=count,raw_matches=raw,output_matches=output,postprocess_failures=sum(not r['postprocess_ok'] for r in rows),
                paper_eq18_NCM=correct/count,paper_eq19_recall_fraction=correct/raw if raw else 0.,
                paper_eq20_precision_fraction=correct/output if output else 0.,paper_eq21_clipped_pooled_RMSE_px=float(np.sqrt(sq/output)) if output else None,
                paper_SR5_clipped_correspondence_assumption=float(np.mean([r['paper_SR5_clipped_correspondence_assumption'] for r in rows])),
                SR5_untruncated_correspondence_supplement=float(np.mean([r['SR5_untruncated_correspondence_supplement'] for r in rows])),
                released_SR3=float(np.mean([r['released_success3'] for r in rows])),released_success_count=sum(r['released_success3'] for r in rows),
                released_RMSE_mean_px=float(np.mean([r['released_rmse_px'] for r in rows])),
                released_NCM_mean=float(np.mean([r['released_correct_count'] for r in rows])),
                released_precision_macro=float(np.mean([r['released_precision'] for r in rows])),released_recall_macro=float(np.mean([r['released_recall'] for r in rows])),
                released_RMSE_lt1_fraction=float(np.mean([r['released_success1'] for r in rows])))
