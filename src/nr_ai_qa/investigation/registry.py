"""Read and bind historical evidence; observations never come from model prose."""
import hashlib
import json
from pathlib import Path

from nr_ai_qa.coverage_v2.gap_planner import load_baseline
from nr_ai_qa.investigation.models import AnomalyRecord, Hypothesis
from nr_ai_qa.qa.runner import PINNED_COMMIT

ROOT=Path(__file__).resolve().parents[3]
MODEL=ROOT/'specs/coverage_models/pusch_v2_1.yaml'


def file_hash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_anomalies():
    baseline=load_baseline()
    model_sha=file_hash(MODEL)
    bg_path=ROOT/'reports/pusch/bg-boundary.json'; bg=json.loads(bg_path.read_text())
    if bg['commit']!=PINNED_COMMIT or bg['gpu']!='NVIDIA H20': raise ValueError('BG provenance mismatch')
    bg_case_path=ROOT/'reports/ldpc/evidence/BG-R067.json'
    bg_case=json.loads(bg_case_path.read_text())
    if (bg_case.get('SDK_commit')!=PINNED_COMMIT or bg_case.get('GPU')!='NVIDIA H20' or
            bg_case.get('actual_result',{}).get('gpu_execution_started') is not True or
            not bg_case['actual_result'].get('payload_sha256')):
        raise ValueError('Original BG case provenance or input hash missing')
    probe=next(x for x in bg['probes'] if x['A']==3824 and x['R_python_repr']=='0.67')
    rows=json.loads((ROOT/'reports/coverage_v2/v21-gpu-final-r2-20261127/execution_results.json').read_text())
    audits=baseline['audits']
    sources={}
    for cid in ('V21-F02-NOISE-VARIANCE-BIAS','V21-F01-DMRS-MISMATCH','V21-AWGN-LOW'):
        row=next(x for x in rows if x['case_id']==cid)
        if not any(a['case_id']==cid and a['record_valid'] for a in audits):
            raise ValueError('Historical row failed provenance qualification')
        sources[cid]=row
    findings=[]
    def add(**x): findings.append(AnomalyRecord.model_validate(x).model_dump())
    add(anomaly_id='BG-R067',source_run_id='stage2-bg',case_id='BG-R067',sut_module='ldpc_base_graph',
        observation_type='native_vs_python_threshold',observed_values=probe,
        expected_values={'spec_bg':2,'scope':'component-level'},oracle_check_ids=['SPEC_BG','PARITY_ROW_ZERO'],
        evidence_ids=['reports/pusch/bg-boundary.json','reports/ldpc/evidence/BG-R067.json'],
        input_sha256=bg_case['actual_result']['payload_sha256'],sdk_commit=PINNED_COMMIT,
        model_sha256=model_sha,reproduction_status='HISTORICAL_GPU',initial_classification='POTENTIAL_SDK_DEFECT',investigation_status='OPEN')
    for anomaly,cid,kind in [('NOISE-VARIANCE','V21-F02-NOISE-VARIANCE-BIAS','noise_fault'),
                              ('DMRS-MISMATCH','V21-F01-DMRS-MISMATCH','dmrs_fault'),
                              ('LOW-SNR-AWGN','V21-AWGN-LOW','awgn')]:
        row=sources[cid]; a=row['actual_result']; params=row['test_parameters']
        if kind=='noise_fault':
            controlled=(a['clean_input']['equalizer_noise_offset_db']==0 and a['injected_input']['equalizer_noise_offset_db']==36
                        and any(f.get('llr_difference',{}).get('fraction_changed',0)>=.1 for f in a['frames']))
        elif kind=='dmrs_fault':
            controlled=(a['clean_input']['dmrs_scrambling_id']!=a['injected_input']['dmrs_scrambling_id'] and
                        any(f.get('payload_difference') or f.get('crc_changed') for f in a['frames']))
        else: controlled=False
        classification=('CONTROLLED_INJECTION' if controlled else
                        'EXPECTED_CHANNEL_ERROR' if kind=='awgn' and params['snr_db']<0 and a.get('tb_errors',0)>0 and
                        a.get('samples',0)>0 and a.get('snr_definition') and a.get('bler_ci95_wilson') else 'UNRESOLVED')
        path='reports/coverage_v2/v21-gpu-final-r2-20261127/'+row['evidence_path']
        add(anomaly_id=anomaly,source_run_id='v21-gpu-final-r2-20261127',case_id=cid,sut_module='pusch_receiver',
            observation_type=kind,observed_values={'samples':a.get('samples'),'detections':a.get('detections'),
                'crc_failures':a.get('crc_failures'),'payload_errors':a.get('payload_errors'),'input':a.get('injected_input')},
            expected_values={'interpretation':'controlled or sampled experiment'},oracle_check_ids=['PAIRED_OUTPUT' if controlled else 'AWGN_STATISTICS'],
            evidence_ids=[path],input_sha256=row['v2_binding']['input_sha256'],sdk_commit=PINNED_COMMIT,model_sha256=model_sha,
            reproduction_status='HISTORICAL_GPU',initial_classification=classification,investigation_status='OPEN')
    harness_input=ROOT/'reports/coverage_v2/v22-smoke-20261127/cases/V22-M4-P32-D41-R1/input.json'
    add(anomaly_id='HARNESS-CANDIDATE-ID',source_run_id='v22-smoke-20261127',case_id='V22-M4-P32-D41-R1',
        sut_module='coverage_orchestrator',observation_type='documented_key_error',
        observed_values={'documented':'candidate_id/case_id mismatch','traceback_artifact':'NOT_FOUND'},expected_values={},
        oracle_check_ids=['HARNESS_CALL_PATH'],evidence_ids=['docs/v2_2_results.md',str(harness_input.relative_to(ROOT))],
        input_sha256=file_hash(harness_input),
        sdk_commit=PINNED_COMMIT,model_sha256=model_sha,reproduction_status='TRACEBACK_UNAVAILABLE',
        initial_classification='UNRESOLVED',investigation_status='NEEDS_HUMAN_REVIEW')
    return findings


def hypotheses():
    data=[
      ('H-BG-THRESHOLD','BG-R067','Different threshold constants select different base graphs.', ['ldpc_helper','native_bg'],['BG-COMPONENT'], 'GPU native and helper selections differ where 2/3 < R <= 0.67.', 'No threshold difference in the examined interval.'),
      ('H-BG-CB-SIZE','BG-R067','Base graph selection changes the code-block size.', ['ldpc_geometry'],['BG-COMPONENT'], 'Actual helper K and native geometry differ for the same input.', 'K is identical for all discriminating inputs.'),
      ('H-BG-DECODER-SLICE','BG-R067','The helper-selected K may change decoder slicing and payload recovery.', ['ldpc_decoder'],['BG-DECODER'], 'Raw/native output, wrapper slice and payload show a concrete mismatch.', 'A sufficiently broad executable domain proves no mismatch.'),
      ('H-BG-PRODUCTION-REACHABILITY','BG-R067','Regular MCS table target rates may not enter the mismatch interval.', ['mcs_tables'],['BG-COMPONENT'], 'Enumerated supported MCS rates have no rates in the interval.', 'A supported MCS rate falls inside the interval.'),
      ('H-NOISE-LLR-SCALING','NOISE-VARIANCE','Receiver noise bias changes effective LLR magnitude.', ['pusch_equalizer'],['NOISE-NUMERIC'], 'Same-IQ biased LLRs differ beyond clean repeat variation.', 'No difference beyond clean baseline.'),
      ('H-NOISE-NUMERICAL-STABILITY','NOISE-VARIANCE','Observed LLR differences may be only repeat numerical variation.', ['pusch_equalizer'],['NOISE-NUMERIC'], 'Biased difference is within clean-repeat variation.', 'Measured biased difference exceeds clean-repeat variation and predeclared threshold.'),
      ('H-NOISE-BLER-IMPACT','NOISE-VARIANCE','The controlled bias changes paired error probability near a fixed transition point.', ['pusch_receiver'],['NOISE-STAT'], 'Exact paired McNemar p < .05 with nonzero discordance.', 'A sufficiently powered predeclared equivalence test rejects a material effect.'),
      ('H-NOISE-NO-DETECTABLE-IMPACT','NOISE-VARIANCE','This finite experiment may not detect a paired BLER difference.', ['pusch_receiver'],['NOISE-STAT'], 'Paired test does not reject at .05; no equivalence is implied.', 'Paired test rejects at .05.'),
      ('H-HARNESS','HARNESS-CANDIDATE-ID','The documented candidate identity mismatch originated in the QA orchestrator.', ['coverage_orchestrator'],['HARNESS-AUDIT'], 'Original traceback and corrected call path are independently available.', 'Original traceback identifies an unrelated source.'),
    ]
    return [Hypothesis(hypothesis_id=i,anomaly_id=a,statement=s,affected_modules=m,
            required_discriminating_tests=t,acceptance_criteria=ac,rejection_criteria=rc,
            uncertainties=['Restricted profile and finite observations.']).model_dump() for i,a,s,m,t,ac,rc in data]
