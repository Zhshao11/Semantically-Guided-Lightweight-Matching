import numpy as np
from sglm.fhreg_metric_rules import errors_under_reference,released_cleaned_metric,evaluate_metric_rules,aggregate_metric_rules


def case(errors):
    src=np.column_stack([np.arange(len(errors))*10.,np.arange(len(errors))*3.])
    dst=src+np.column_stack([errors,np.zeros(len(errors))]);return src,dst,np.eye(3)


def test_exact_gt_and_transform_direction():
    s=np.array([[0.,0.],[2.,3.],[4.,1.]])
    A=np.array([[1.1,.2,4.],[-.1,.9,-3.]])
    t=s@A[:,:2].T+A[:,2]
    assert np.allclose(errors_under_reference(s,t,A),0)


def test_thresholds_are_strict_and_insufficient_correct_points_fail():
    s,t,A=case([0.,2.999,3.,5.])
    r=released_cleaned_metric(s,t,A)
    assert r['correct_unique_target_count']==2 and r['rmse_px']==5 and not r['success3']


def test_GT_cleaned_success_can_hide_many_bad_predictions():
    s,t,A=case([1.,1.,1.]+[100.]*97)
    r=evaluate_metric_rules(s,t,s,t,A)
    assert r['released_success3'] and abs(r['released_rmse_px']-1)<1e-12
    assert not r['SR5_untruncated_correspondence_supplement']
    assert r['paper_SR5_clipped_correspondence_assumption']


def test_target_uniqueness_is_after_GT_cleaning():
    s=np.array([[0.,0.],[1.,0.],[10.,0.],[20.,0.]])
    t=np.array([[0.,0.],[0.,0.],[10.,0.],[20.,0.]])
    r=released_cleaned_metric(s,t,np.eye(3))
    assert r['correct_unique_target_count']==3 and r['rmse_px']==0


def test_failure_kept_in_denominator_and_paper_RMSE_is_point_pooled():
    s,t,A=case([1.,1.,1.]);good=evaluate_metric_rules(s,t,s,t,A)
    s,t,A=case([10.]*9);bad=evaluate_metric_rules(s,t,s,t,A)
    empty=evaluate_metric_rules(s[:0],t[:0],s[:0],t[:0],A,False)
    a=aggregate_metric_rules([good,bad,empty])
    assert a['pairs']==3 and a['released_SR3']==1/3 and a['postprocess_failures']==1
    assert np.isclose(a['paper_eq21_clipped_pooled_RMSE_px'],np.sqrt((3+9*25)/12))
    assert a['released_RMSE_mean_px']==11/3


def test_macro_release_ratios_differ_from_paper_sum_ratios():
    s,t,A=case([1.,1.,1.]);r1=evaluate_metric_rules(s,t,s,t,A)
    s,t,A=case([1.]*3+[10.]*27);r2=evaluate_metric_rules(s,t,s,t,A)
    a=aggregate_metric_rules([r1,r2])
    assert np.isclose(a['released_precision_macro'],.55)
    assert np.isclose(a['paper_eq20_precision_fraction'],6/33)
    assert a['released_recall_macro']==1
