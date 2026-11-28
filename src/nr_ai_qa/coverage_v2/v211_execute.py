"""One bounded V2.1.1 GPU run; every case uses the existing strict runner."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from nr_ai_qa.coverage_v2.combinatorial import generate_combined_rows, trusted_golden_rows
from nr_ai_qa.coverage_v2.executor import CoverageExecutor
from nr_ai_qa.coverage_v2.partitions import build_case
from nr_ai_qa.coverage_v2.planner import candidate_obligations, evaluate_candidate_coverage_gain
from nr_ai_qa.coverage_v2.reporting import write_json

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / 'reports/coverage_v2/v21-gpu-final-r2-20261127'
MODEL = ROOT / 'specs/coverage_models/pusch_v2_1.yaml'


def planned(case, uncovered):
    case = case.model_dump(mode='json')
    gain = evaluate_candidate_coverage_gain(case, uncovered)
    if not gain['valid']:
        raise ValueError(gain['rejection_reason'])
    return {'case_id': case['case_id'], 'input': case, 'target_obligation_ids': gain['target_obligations'],
            'predicted_new_obligations': gain['predicted_new_obligations'],
            'estimated_execution_cost': gain['estimated_execution_cost']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--max-cases', type=int, default=30)
    parser.add_argument('--max-gpu-seconds', type=float, default=600)
    args = parser.parse_args()
    if not (1 <= args.max_cases <= 30 and 1 <= args.max_gpu_seconds <= 600):
        parser.error('max-cases <=30 and max-gpu-seconds <=600 required')
    if not args.run_id.replace('-', '').replace('_', '').isalnum():
        parser.error('invalid run id')
    root = ROOT / 'reports/coverage_v2' / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    (root / 'model_sha256.txt').write_text(sha + '\n')
    old_obligations = json.loads((OLD / 'obligations.json').read_text())
    uncovered = {o['obligation_id'] for o in old_obligations if o['status'] != 'VERIFIED_PASS'}
    smoke = [planned(build_case(case_id='V211-CONSISTENCY', mcs=4, num_prbs=32,
                                test_type='consistency', samples=2), uncovered),
             planned(build_case(case_id='V211-SMOKE-MCS1', mcs=1, num_prbs=32), uncovered)]
    candidates = []
    for mcs in (3, 5, 7, 8, 9):
        candidates.append(build_case(case_id=f'V211-MCS-{mcs}', mcs=mcs, num_prbs=32))
    matrix, _ = generate_combined_rows(seed=20261127, initial_rows=trusted_golden_rows())
    for i, r in enumerate(matrix):
        candidates.append(build_case(case_id=f'V211-COMBO-{i:02d}', mcs=r['mcs'], num_prbs=r['num_prbs'],
                                     dmrs_id=r['dmrs_id'], num_rx_ant=r['num_rx_ant'], seed=7000+i))
    remaining = set(uncovered)
    for row in smoke:
        remaining.difference_update(row['predicted_new_obligations'])
    selected = []
    # Choose by uncovered high-priority rule, MCS, then combinations, divided by cost.
    while candidates and len(selected) < min(12, args.max_cases - len(smoke)):
        scored = [planned(c, remaining) for c in candidates]
        def score(p):
            ids = p['predicted_new_obligations']
            return sum(10 if x == 'IO-FUSED-SEPARABLE' else 6 if x.startswith('MCS-') else
                       3 if x.startswith('TRIPLE-') else 2 if x.startswith('PAIR-') else 1 for x in ids) / p['estimated_execution_cost']
        winner = max(scored, key=score)
        if score(winner) <= 0:
            break
        selected.append(winner)
        remaining.difference_update(winner['predicted_new_obligations'])
        candidates = [c for c in candidates if c.case_id != winner['case_id']]
    # Exploration precedes a possible separate 64-TB confirmation.
    scans = [planned(build_case(case_id=f'V211-AWGN-{i}', mcs=4, num_prbs=32,
                                test_type='awgn', snr_db=snr, samples=16, seed=8100+i,
                                requirement_ids=['MODEL-PUSCH-AWGN']), uncovered)
             for i, snr in enumerate((-5.0, -4.5, -4.0, -3.5))]
    queue = (smoke + selected + scans)[:args.max_cases]
    write_json(root / 'execution_plan.json', {'cases': queue, 'max_gpu_seconds': args.max_gpu_seconds,
                                              'model_sha256': sha})
    executor = CoverageExecutor(ROOT, root, max_gpu_seconds=args.max_gpu_seconds)
    start = time.monotonic()
    records = executor.execute(queue[:2], model_sha256=sha, max_cases=args.max_cases)
    write_json(root / 'execution_results.json', records)
    if len(records) != 2 or any(r['status'] != 'PASS' for r in records):
        print('SMOKE_FAILED', root)
        return 1
    executor.max_gpu_seconds = max(0, args.max_gpu_seconds - (time.monotonic() - start))
    records += executor.execute(queue[2:], model_sha256=sha, max_cases=args.max_cases)
    write_json(root / 'execution_results.json', records)
    mixed = next((r for r in records if r.get('test_parameters', {}).get('test_type') == 'awgn'
                  and 0 < r.get('actual_result', {}).get('tb_errors', 0) <
                  r.get('actual_result', {}).get('samples', 0)), None)
    if mixed and len(records) < args.max_cases and time.monotonic() - start < args.max_gpu_seconds:
        p = planned(build_case(case_id='V211-AWGN-CONFIRM', mcs=4, num_prbs=32, test_type='awgn',
                               snr_db=mixed['test_parameters']['snr_db'], samples=64, seed=9100,
                               requirement_ids=['MODEL-PUSCH-AWGN']), uncovered)
        queue.append(p)
        write_json(root / 'execution_plan.json', {'cases': queue, 'max_gpu_seconds': args.max_gpu_seconds,
                                                  'model_sha256': sha})
        executor.max_gpu_seconds = max(0, args.max_gpu_seconds - (time.monotonic() - start))
        records += executor.execute([p], model_sha256=sha, max_cases=args.max_cases)
        write_json(root / 'execution_results.json', records)
    print('run_id', args.run_id, 'records', len(records), 'seconds', round(time.monotonic()-start, 2))
    return int(any(r.get('status') not in {'PASS', 'EXPECTED_DETECTION', 'INCONCLUSIVE'} for r in records))


if __name__ == '__main__':
    raise SystemExit(main())
