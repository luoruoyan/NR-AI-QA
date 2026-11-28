"""Requalify the two historical runs under the pinned model before planning."""
import hashlib
import json
from pathlib import Path

from nr_ai_qa.coverage_v2.cli import ROOT, MODEL_DEFAULT, OUT_ROOT
from nr_ai_qa.coverage_v2.hardening import audit_obligation
from nr_ai_qa.coverage_v2.obligations import load_obligations

BASELINE = OUT_ROOT / 'v211-harden-20261127'
HISTORICAL = OUT_ROOT / 'v21-gpu-final-r2-20261127'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_baseline():
    model_hash = digest(MODEL_DEFAULT)
    for src in (BASELINE, HISTORICAL):
        if (src / 'model_sha256.txt').read_text().strip() != model_hash:
            raise ValueError('MODEL_HASH_MISMATCH')
    manifest = json.loads((BASELINE / 'sdk_probe_manifest.json').read_text())
    probe = BASELINE / 'sdk_tbs_probe.json'
    log = (ROOT / manifest['container_log']).resolve()
    if (not log.is_relative_to(ROOT / 'logs') or not log.is_file() or manifest.get('exit_code') != 0 or
            digest(probe) != manifest.get('output_sha256') or digest(log) != manifest.get('log_sha256')):
        raise ValueError('Historical SDK probe manifest does not verify')
    probes = {x['case_id']: x for x in json.loads(probe.read_text())}
    model, objects = load_obligations(MODEL_DEFAULT)
    obligations = {o.obligation_id: o.model_dump(mode='json') for o in objects}
    seen = {oid: [] for oid in obligations}
    audits = []
    for src in (HISTORICAL, BASELINE):
        plan = json.loads((src / 'execution_plan.json').read_text())
        cases = {x['case_id']: x for x in plan['cases']}
        for row in json.loads((src / 'execution_results.json').read_text()):
            item = cases.get(row['case_id'])
            if not item:
                raise ValueError('Historical case is missing its plan')
            for oid in item.get('target_obligation_ids', []):
                if oid not in obligations:
                    continue
                audit = audit_obligation(row, src, obligations[oid], item['input'], model_hash,
                                         probes.get(row['case_id']))
                audit['source_run'] = src.name
                audits.append(audit)
                seen[oid].append(audit['status'])
    priority = ('VERIFIED_FAIL', 'VERIFIED_PASS', 'INCONCLUSIVE', 'EXERCISED_UNQUALIFIED', 'BLOCKED')
    statuses = {}
    for oid, ob in obligations.items():
        statuses[oid] = ('PENDING_SPEC_REVIEW' if ob['status'] == 'PENDING_SPEC_REVIEW' else
                         next((s for s in priority if s in seen[oid]), 'NOT_EXERCISED'))
    reported = json.loads((BASELINE / 'coverage_summary.json').read_text())
    for category, entry in reported['categories'].items():
        actual = sum(statuses[oid] == 'VERIFIED_PASS' for oid, ob in obligations.items()
                     if ob['coverage_type'] == category)
        if actual != entry['verified_pass_count']:
            raise ValueError(f'BASELINE_REQUALIFICATION_MISMATCH: {category} {actual}')
    saved_gaps = {x['obligation_id']: x['status'] for x in json.loads((BASELINE / 'coverage_gaps.json').read_text())}
    actual_gaps = {oid: status for oid, status in statuses.items() if status != 'VERIFIED_PASS'}
    if saved_gaps != actual_gaps:
        raise ValueError('BASELINE_GAP_REQUALIFICATION_MISMATCH')
    return {'model': model, 'model_sha256': model_hash, 'obligations': obligations,
            'statuses': statuses, 'audits': audits, 'summary': reported,
            'baseline_run': BASELINE.name}


def uncovered(snapshot):
    return [snapshot['obligations'][oid] | {'state': status}
            for oid, status in snapshot['statuses'].items()
            if status not in ('VERIFIED_PASS', 'OUT_OF_SCOPE', 'PENDING_SPEC_REVIEW')]
