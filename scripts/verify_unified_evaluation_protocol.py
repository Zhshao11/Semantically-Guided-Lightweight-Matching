#!/usr/bin/env python3
"""Verify the frozen protocol and accounting, without training or model inference."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def linear_quantile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def geometry_checks(config, plan):
    import cv2
    import numpy as np
    from sglm.evaluation import (
        estimate_from_correspondences, evaluate_transform, fixed_synthetic_probes,
        summarize_evaluations,
    )
    from sglm.geometry import transform_points
    from sglm.sar_reference_geometry import restore_resized_coordinates

    cv2.setNumThreads(config['timing']['opencv_threads'])
    mask = np.ones((256, 256), np.float32)
    # Check all frozen affine/probe pairs; no images or predictions are loaded.
    probe_counts, probe_digest = [], hashlib.sha256()
    max_truth_error = 0.0
    for sample in plan['samples']:
        A = np.asarray(sample['A_forward'], np.float64)
        # The all-valid mask here checks the geometry interface only. Real SAR_aug
        # masks and resulting probe hashes must be checked by each experiment.
        source, target = fixed_synthetic_probes(A, optical_mask=mask, sar_aug_mask=mask)
        result = evaluate_transform(A, source, target, thresholds=(3, 5))
        require(result['solved'] and result['rmse_px'] < 1e-10, 'Truth matrix interface failed')
        probe_counts.append(len(source))
        probe_digest.update(sample['pair_id'].encode())
        probe_digest.update(np.asarray(source, dtype='<f8').tobytes())
        probe_digest.update(np.asarray(target, dtype='<f8').tobytes())
        max_truth_error = max(max_truth_error, result['rmse_px'])

    source, target = fixed_synthetic_probes(np.eye(3), optical_mask=mask, sar_aug_mask=mask)
    wrong = np.array([[1., 0., 5.], [0., 1., -3.]])
    result = evaluate_transform(wrong, source, target, thresholds=(3, 5))
    require(abs(result['rmse_px'] - math.sqrt(34)) < 1e-10, 'Wrong transform error mismatch')
    on_threshold = evaluate_transform(np.array([[1., 0., 3.], [0., 1., 0.]]), source, target, thresholds=(3, 5))
    require(not on_threshold['success']['3'] and on_threshold['success']['5'], 'Strict threshold violated')
    on_five = evaluate_transform(np.array([[1., 0., 5.], [0., 1., 0.]]), source, target, thresholds=(3, 5))
    require(not on_five['success']['5'], 'Strict 5px threshold violated')
    empty = estimate_from_correspondences(np.empty((0, 2)), np.empty((0, 2)), np.empty(0), config['geometry'], seed=20261125)
    collinear = np.array([[10., 10.], [20., 20.], [30., 30.], [40., 40.]])
    degenerate = estimate_from_correspondences(collinear, collinear, np.ones(4), config['geometry'], seed=20261125)
    require(not empty['success'] and not degenerate['success'], 'Failure interface violated')
    records = [evaluate_transform(np.eye(3), source, target, thresholds=(3, 5)), result,
               evaluate_transform(None, source, target, thresholds=(3, 5), status=empty['status']),
               evaluate_transform(None, source, target, thresholds=(3, 5), status=degenerate['status'])]
    summary = summarize_evaluations(records, thresholds=(3, 5))
    require(summary['image_pairs'] == 4 and summary['failed_pairs'] == 2 and summary['success_rate@5px'] == .25,
            'Failures removed from SR denominator')

    points = np.array([[1.25, 3.75], [50.5, 120.25], [230.5, 217.5]], np.float32)
    native = (points + .5) * 2 - .5
    restored = restore_resized_coordinates(native, (256, 256), (512, 512))
    require(float(np.max(np.abs(restored - points))) < 1e-3, '256/512 round trip failed')
    # No network: differing crop and asymmetric padding, then known affine.
    P_source = np.array([[2., 0., -12.5], [0., 1.5, 7.25], [0., 0., 1.]])
    P_target = np.array([[1.25, 0., 5.5], [0., 2., -8.75], [0., 0., 1.]])
    affine = np.array([[.98, -.12, 9.], [.09, 1.03, -4.], [0., 0., 1.]])
    T_native = P_target @ affine @ np.linalg.inv(P_source)
    T_restored = np.linalg.inv(P_target) @ T_native @ P_source
    expected = transform_points(points, affine)
    error = float(np.max(np.linalg.norm(transform_points(points, T_restored) - expected, axis=1)))
    inverse_error = float(np.max(np.linalg.norm(transform_points(expected, np.linalg.inv(affine)) - points, axis=1)))
    require(max(error, inverse_error) < 1e-3, 'Crop/pad/affine coordinate chain failed')
    return dict(status='passed', numpy=np.__version__, opencv=cv2.__version__, opencv_threads=cv2.getNumThreads(),
                frozen_affines_checked=len(probe_counts), max_truth_rmse_px=max_truth_error,
                artificial_probe_count_min=min(probe_counts), artificial_probe_count_max=max(probe_counts),
                artificial_probe_digest_sha256=probe_digest.hexdigest(),
                wrong_transform_rmse_px=result['rmse_px'], empty_match_status=empty['status'],
                collinear_status=degenerate['status'], failure_fixture_SR5=summary['success_rate@5px'],
                crop_pad_affine_max_error_px=error, inverse_max_error_px=inverse_error,
                note='Artificial interface check. All-valid masks are not actual warped SAR masks; this is not an experiment-specific probe freeze or model acceptance.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/unified_registration_evaluation_v1.json')
    parser.add_argument('--check-geometry', action='store_true', help='Use existing NumPy/OpenCV evaluator on artificial inputs')
    parser.add_argument('--output', help='Optional JSON verification report, relative to repository root')
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = json.loads(config_path.read_text())
    require(config['protocol_id'] == 'SGLM-REG-AFFINE-v1.0', 'Unexpected protocol')
    release_freeze = json.loads((ROOT / 'reports/unified_evaluation_v1/freeze.json').read_text())
    for name, expected in release_freeze['release_files'].items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected,
                f'Released protocol file changed: {name}; preserve v1.0 and create a new version')
    for name, expected in config['artifacts'].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        require(actual == expected, f'Frozen artifact changed: {name}; create a new protocol version')
    data = config['data']
    plan = json.loads((ROOT / data['validation']['plan']).read_text())
    samples = plan['samples']
    require(len(samples) == data['validation']['pairs'] == 952, 'Validation count')
    ids = [s['pair_id'] for s in samples]
    require(len(set(ids)) == 952 and all('/256/val/' in i for i in ids), 'Invalid/duplicate validation pair IDs')
    for sample in samples:
        matrix = sample['A_forward']
        require(len(matrix) == 2 and all(len(row) == 3 for row in matrix), 'Affine shape')
        require(all(math.isfinite(x) for row in matrix for x in row), 'Nonfinite affine')
        require(abs(matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]) > 1e-12, 'Singular affine')
    train = [json.loads(line) for line in (ROOT / data['train']['manifest']).read_text().splitlines() if line.strip()]
    require(len(train) == data['train']['pairs'] == 7912, 'Training count')
    require(len({r['pair_id'] for r in train}) == 7912, 'Duplicate training IDs')
    joint = {(r['optical']['decoded_sha256'], r['sar']['decoded_sha256']) for r in train}
    require(len(joint) == 7912, 'Duplicate joint optical/SAR training contents')
    test = json.loads((ROOT / data['test']['inventory']).read_text())
    require(len(test) == 1696, 'Test inventory count')
    with (ROOT / 'reports/t09_audit_v1/validation_parent_groups.csv').open() as handle:
        parents = list(csv.DictReader(handle))
    require({r['pair_id'] for r in parents} == set(ids) and len(parents) == 952, 'Parent coverage')
    require(all(r['parent_status'] == 'verified' for r in parents), 'Parent verification status')
    counts = {}
    for r in parents:
        counts[r['parent_pair_id']] = counts.get(r['parent_pair_id'], 0) + 1
    require(len(counts) == 238 and set(counts.values()) == {4}, 'Parent grouping')
    subsets = json.loads((ROOT / 'reports/t05_frozen_v1/subsets.json').read_text())
    require(data['timing_indices'] == subsets['timing_indices'] and len(set(data['timing_indices'])) == 24, 'Timing subset mismatch')
    require([ids[i] for i in data['timing_indices']] == data['timing_pair_ids'], 'Timing pair identity mismatch')
    require(data['diagnostic_indices'] == subsets['diagnostic_indices'] and len(data['diagnostic_indices']) == 96, 'Diagnostic subset')
    for key in ['ransac_threshold_px', 'ransac_min_inliers', 'ransac_max_iterations', 'ransac_confidence', 'minimum_match_score']:
        require(config['geometry'][key] == plan['config']['evaluation'][key], f'Changed geometry: {key}')

    # Accounting replay only: never present old cached predictions as a new run.
    ledger_path = ROOT / 'reports/light_fine_v1/pair_results.json'
    ledger = json.loads(ledger_path.read_text())
    require([r['pair_id'] for r in ledger] == ids, 'Cached baseline ledger IDs/order')
    evaluations = [r['branches']['T05']['evaluation'] for r in ledger]
    for e in evaluations:
        error = e['rmse_px']
        solved = e['solved'] and error is not None and math.isfinite(error)
        for t in (3, 5):
            require(e['success'][str(t)] == bool(solved and error < t), 'Cached SR flag mismatch')
    errors = [e['rmse_px'] for e in evaluations if e['solved'] and e['rmse_px'] is not None]
    baseline = dict(source=str(ledger_path.relative_to(ROOT)), source_sha256=hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
                    pairs=len(ledger), solved_pairs=len(errors), success3=sum(e['success']['3'] for e in evaluations),
                    success5=sum(e['success']['5'] for e in evaluations),
                    rmse_median_px=linear_quantile(errors, .5), rmse_p90_px=linear_quantile(errors, .9),
                    scope='Existing T05 cached ledger accounting only; no new predictions, geometry replay, or timing migration')
    with (ROOT / 'reports/light_fine_v1/overall.csv').open() as handle:
        previous = next(r for r in csv.DictReader(handle) if r['group'] == 'T05')
    require(baseline['success3'] == 310 and baseline['success5'] == 492, 'Baseline count regression')
    require(abs(baseline['rmse_median_px'] - float(previous['solved_median_rmse_px'])) < 1e-10, 'Median accounting mismatch')
    require(abs(baseline['rmse_p90_px'] - float(previous['probe_RMSE_P90_px'])) < 1e-10, 'P90 accounting mismatch')
    baseline.update(SR3=baseline['success3']/952, SR5=baseline['success5']/952)
    report = dict(protocol_id=config['protocol_id'], status='passed',
                  config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                  artifact_hashes_checked=len(config['artifacts']), training_pairs=len(train), joint_unique_training_pairs=len(joint),
                  validation_pairs=952, verified_parent_groups=len(counts), timing_pairs=24, test_inventory_pairs=len(test),
                  test_images_read=False, training_performed=False, model_inference_performed=False,
                  baseline_accounting=baseline, geometry_checks='not_requested',
                  historical_timing_compatible=False, timing_remeasurement_required=True)
    if args.check_geometry:
        report['geometry_checks'] = geometry_checks(config, plan)
    if args.output:
        output = ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
