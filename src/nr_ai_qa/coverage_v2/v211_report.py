"""Requalify V2.1 and V2.1.1 records without changing historical artifacts."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

from nr_ai_qa.coverage_v2.cli import MODEL_DEFAULT, OUT_ROOT, _write_matrices
from nr_ai_qa.coverage_v2.combinatorial import generate_combined_rows, trusted_golden_rows, verify_pairwise
from nr_ai_qa.coverage_v2.hardening import audit_obligation, tbs_trace
from nr_ai_qa.coverage_v2.obligations import load_obligations
from nr_ai_qa.coverage_v2.reporting import write_json, write_matrix_csv
from nr_ai_qa.coverage_v2.detection_matrix import fault_detection_summary


def csv_write(path, rows):
    fields = sorted({k for row in rows for k in row})
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    args = p.parse_args()
    root = OUT_ROOT / args.run_id
    if not root.is_dir() or not (root / 'execution_results.json').is_file():
        raise ValueError('run does not exist or has no results')
    sha_current = hashlib.sha256(MODEL_DEFAULT.read_bytes()).hexdigest()
    for src in (OUT_ROOT / 'v21-gpu-final-r2-20261127', root):
        if (src / 'model_sha256.txt').read_text().strip() != sha_current:
            raise ValueError(f'coverage model changed since {src.name}; cannot reuse denominator')
    model, obligations = load_obligations(MODEL_DEFAULT)
    write_json(root / 'coverage_model_snapshot.json', model)
    obs = [o.model_dump(mode='json') for o in obligations]
    omap = {o['obligation_id']: o for o in obs}
    combined, opt = generate_combined_rows(seed=20261127, initial_rows=trusted_golden_rows())
    pair, triple = verify_pairwise(combined), verify_pairwise(combined, strength=3)
    historic = OUT_ROOT / 'v21-gpu-final-r2-20261127' / 'threeway_matrix.csv'
    with historic.open(newline='') as stream:
        prior_threeway_rows = sum(1 for _ in csv.DictReader(stream))
    opt.update(initial_threeway_rows=prior_threeway_rows,
               pairs_covered=pair['covered_count'], triples_covered=triple['covered_count'])
    from nr_ai_qa.qa.pusch_oracle import expected_tbs
    for row in combined:
        row.update(tb_size=expected_tbs(row['mcs'], row['num_prbs']), snr_db=30.0,
                   gpu_qualification='GPU_NOT_YET_TESTED')
    write_matrix_csv(root / 'combined_matrix.csv', combined)
    write_json(root / 'combined_coverage.json', {'pairwise': pair, 'threeway': triple})
    write_json(root / 'matrix_optimization.json', opt)
    _write_matrices(root, 20261127)
    probe_file = root / 'sdk_tbs_probe.json'
    manifest_file = root / 'sdk_probe_manifest.json'
    probes = {}
    if probe_file.exists() and manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        log_path = (OUT_ROOT.parents[1] / manifest['container_log']).resolve()
        if (manifest.get('exit_code') != 0 or not log_path.is_file() or
            hashlib.sha256(probe_file.read_bytes()).hexdigest() != manifest.get('output_sha256') or
            hashlib.sha256(log_path.read_bytes()).hexdigest() != manifest.get('log_sha256')):
            raise ValueError('SDK probe provenance or digest mismatch')
        probes = {x['case_id']: x for x in json.loads(probe_file.read_text())}
    audits, traces, records, record_audits = [], [], [], []
    for src in (OUT_ROOT / 'v21-gpu-final-r2-20261127', root):
        data = json.loads((src / 'execution_results.json').read_text())
        plan = json.loads((src / 'execution_plan.json').read_text())
        cases = {x['case_id']: x for x in plan['cases']}
        sha = (src / 'model_sha256.txt').read_text().strip()
        for row in data:
            if row['case_id'] not in cases:
                continue
            item = cases[row['case_id']]
            case = item['input']
            records.append(row)
            from nr_ai_qa.coverage_v2.evidence import qualify_record
            record = qualify_record(row, src, item.get('target_obligation_ids', []), input_case=case,
                                    model_sha256=sha, obligations=[])
            record_audits.append({'case_id': row['case_id'], 'source_run': src.name,
                                  'record_valid': record['execution_valid'] and record['observation_valid'],
                                  'source_type': record['source_type'], 'failed_checks': record['failed_checks'],
                                  'evidence_paths': record['supporting_evidence_paths']})
            trace = tbs_trace(case['mcs'], case['num_prbs'])
            trace.update(case_id=row['case_id'], sdk_observation=probes.get(row['case_id']),
                         allocation_record_is_sdk_return=False)
            traces.append(trace)
            for oid in item.get('target_obligation_ids', []):
                if oid in omap:
                    audit = audit_obligation(row, src, omap[oid], case, sha, probes.get(row['case_id']))
                    audit['source_run'] = src.name
                    audits.append(audit)
    write_json(root / 'obligation_evidence_audit.json', audits)
    csv_write(root / 'obligation_evidence_audit.csv', audits)
    write_json(root / 'tbs_branch_evidence.json', traces)
    write_json(root / 'evidence_record_audit.json', record_audits)
    def annotate_matrix(rows):
        for row in rows:
            key = (int(row['mcs']), int(row['num_prbs']), int(row['dmrs_id']), int(row['num_rx_ant']))
            matches = []
            for record in records:
                c = record.get('test_parameters', {})
                actual = record.get('actual_result', {})
                if (c.get('mcs'), c.get('num_prbs'), c.get('dmrs_config', {}).get('scrambling_id'),
                    c.get('num_rx_ant')) == key and actual.get('gpu_execution_started') and actual.get('frames'):
                    matches.append(record)
            case_ids = [r['case_id'] for r in matches]
            row['spec_validation'] = 'SPEC_VALID' if row.get('static_validity') == 'STATIC_VALID' else 'SPEC_INVALID'
            row['spec_validation_scope'] = 'declared fixed profile; not complete PUSCH conformance'
            row['sdk_contract_validation'] = ('SDK_CONTRACT_VALID' if row.get('static_validity') == 'STATIC_VALID'
                                                else 'SDK_CONTRACT_INVALID')
            row['gpu_execution'] = 'GPU_EXECUTED' if matches else 'GPU_NOT_EXECUTED'
            row['gpu_qualification'] = row['gpu_execution']
            row['gpu_basis'] = 'receiver output frames; no CUDA kernel trace' if matches else ''
            row['actual_case_ids'] = case_ids
            row['evidence_record_valid'] = any(x['case_id'] in case_ids and x['record_valid'] for x in record_audits)
            row['any_combination_obligation_verified'] = any(x['case_id'] in case_ids and x['status'] == 'VERIFIED_PASS'
                                                              and omap[x['obligation_id']]['coverage_type'] in ('PAIRWISE', 'THREE_WAY')
                                                              for x in audits)
        return rows
    with (root/'legal_matrix.csv').open(newline='') as stream:
        legal = list(csv.DictReader(stream))
    csv_write(root/'legal_matrix.csv', annotate_matrix(legal))
    csv_write(root/'combined_matrix.csv', annotate_matrix(combined))
    grouped = {}
    for o in obs:
        relevant = [a for a in audits if a['obligation_id'] == o['obligation_id']]
        states = [a['status'] for a in relevant]
        status = ('PENDING_SPEC_REVIEW' if o['status'] == 'PENDING_SPEC_REVIEW' else
                  next((s for s in ('VERIFIED_FAIL', 'VERIFIED_PASS', 'INCONCLUSIVE', 'EXERCISED_UNQUALIFIED', 'BLOCKED') if s in states), 'NOT_EXERCISED'))
        grouped[o['obligation_id']] = o | {'status': status,
            'actual_case_ids': [a['case_id'] for a in relevant],
            'evidence_ids': [a['case_id'] for a in relevant if a['obligation_qualified']]}
    summary = {}
    for kind in ('RULE', 'PARAMETER', 'PAIRWISE', 'THREE_WAY', 'FAULT_DETECTION'):
        target = [o for o in grouped.values() if o['coverage_type'] == kind and o['status'] not in ('PENDING_SPEC_REVIEW', 'OUT_OF_SCOPE')]
        counts = {s: sum(o['status'] == s for o in target) for s in
                  ('NOT_EXERCISED', 'EXERCISED_UNQUALIFIED', 'VERIFIED_PASS', 'VERIFIED_FAIL', 'INCONCLUSIVE', 'BLOCKED')}
        planned = {oid for src in (OUT_ROOT / 'v21-gpu-final-r2-20261127', root)
                   for item in json.loads((src/'execution_plan.json').read_text())['cases']
                   for oid in item.get('target_obligation_ids', [])}
        summary[kind] = {'target_count': len(target), 'planned_count': sum(o['obligation_id'] in planned for o in target),
                         'exercised_count': len(target)-counts['NOT_EXERCISED']-counts['BLOCKED'],
                         'state_counts': counts, 'verified_pass_count': counts['VERIFIED_PASS'],
                         'unsatisfied_obligation_ids': [o['obligation_id'] for o in target if o['status'] != 'VERIFIED_PASS']}
    current = json.loads((root/'execution_results.json').read_text())
    phy = [r for r in current if r.get('actual_result', {}).get('gpu_execution_started') is True and
           r.get('actual_result', {}).get('frames') and r.get('actual_result', {}).get('pyaerial_api')]
    probe_invocations = int(bool(probes))
    counts = {'gpu_phy_case_count': len(phy),
              'gpu_container_invocation_count': len(current) + probe_invocations,
              'gpu_case_container_invocation_count': len(current),
              'sdk_probe_container_invocation_count': probe_invocations,
              'host_contract_case_count': sum(r.get('test_parameters', {}).get('test_type') in ('config_contract', 'iq_contract') for r in current),
              'qualified_evidence_record_count': sum(x['record_valid'] for x in record_audits),
              'qualified_obligation_count': sum(x['verified_pass_count'] + x['state_counts']['VERIFIED_FAIL'] for x in summary.values()),
              'gpu_phy_basis': 'receiver output frames and declared pyAerial APIs; no CUDA kernel trace'}
    write_json(root / 'coverage_summary.json', {'categories': summary, 'execution_counts': counts,
              'model_sha256': (root/'model_sha256.txt').read_text().strip(),
              'note': 'declared domain only; not full PUSCH conformance', 'sources': ['V2.1', args.run_id]})
    gaps = [o for o in grouped.values() if o['status'] not in ('VERIFIED_PASS', 'OUT_OF_SCOPE')]
    write_json(root / 'coverage_gaps.json', gaps)
    rule = [o for o in grouped.values() if o['coverage_type'] == 'RULE']
    by_source = {}
    for source in ('3GPP_REQUIREMENT', 'SDK_INTERFACE_CONTRACT', 'TEST_ASSUMPTION'):
        targets = [o for o in rule if o['category'] == source and o['status'] not in ('PENDING_SPEC_REVIEW', 'OUT_OF_SCOPE')]
        by_source[source] = {'target_count': len(targets), 'states': {s: sum(o['status'] == s for o in targets)
           for s in ('NOT_EXERCISED', 'EXERCISED_UNQUALIFIED', 'VERIFIED_PASS', 'VERIFIED_FAIL', 'INCONCLUSIVE', 'BLOCKED')}}
    write_json(root / 'rule_coverage_by_source.json', {'sources': by_source, 'obligations': rule})
    csv_write(root / 'rule_coverage_by_source.csv', rule)
    fault = fault_detection_summary(records)
    # Clean controls are counted from observations; false alarm rate needs a detector applied to clean data.
    for f in fault['matrix']:
        row = next((r for r in records if r.get('test_parameters', {}).get('test_type') == f['test_type']), None)
        frames = row.get('actual_result', {}).get('frames', []) if row else []
        clean = [x for x in frames if x.get('clean_pass') is True and x.get('iq_sha256')]
        f['valid_clean_control_count'] = len(clean)
        f['source_type'] = f['category']
        f['valid_mutation_count'] = int(f['category'] == 'INJECTED_DEFECT' and
                                        f.get('injection_succeeded') and f.get('clean_baseline_valid'))
        f['detected_mutation_count'] = int(f['valid_mutation_count'] and f.get('qualification_status') == 'QUALIFIED_DETECTION')
        f['false_alarm_count'] = None
        f['false_alarm_rate'] = None
        f['false_alarm_qualification'] = 'INSUFFICIENT_EVIDENCE'
    write_json(root / 'fault_detection_audit.json', fault)
    csv_write(root / 'fault_detection_audit.csv', fault['matrix'])
    sections = [('Coverage summary', summary), ('Execution and evidence counts', counts),
                ('Rule coverage by source', by_source), ('Combination optimization', opt),
                ('Combined matrix with execution status', combined),
                ('Static matrix and GPU execution status', legal), ('TBS branch evidence', traces),
                ('Fault qualification', fault),
                ('Unverified obligations', gaps), ('Per-obligation evidence', audits)]
    (root/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>V2.1.1 coverage</title>' +
        '<h1>V2.1.1 PUSCH evidence audit</h1><p>Declared test domain; not conformance certification.</p>' +
        ''.join('<h2>'+html.escape(k)+'</h2><pre>'+html.escape(json.dumps(v, indent=2))+'</pre>' for k,v in sections))
    print(json.dumps({'run': args.run_id, 'summary': summary, 'rule_sources': by_source, 'matrix': opt}, indent=2))


if __name__ == '__main__':
    main()
