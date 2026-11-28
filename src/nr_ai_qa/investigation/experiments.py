"""Fixed, reviewable experiment catalog and fail-closed validation."""
from nr_ai_qa.investigation.models import DiagnosticExperiment

ORACLES={'PARITY_ROW_ZERO','BG_THRESHOLD','DECODER_SLICE','PAYLOAD_CRC',
         'PAIRED_LLR_DIFFERENCE','EXACT_MCNEMAR','HARNESS_CALL_PATH'}


def catalog():
    values=[
      dict(experiment_id='BG-COMPONENT',anomaly_id='BG-R067',hypothesis_ids=['H-BG-THRESHOLD','H-BG-CB-SIZE','H-BG-PRODUCTION-REACHABILITY'],
           action='PARAMETER_BOUNDARY_SWEEP',parameters={'a_values':[3823,3824,3825],'rate_values':[0.6699,0.67,0.6701], 'seed':382467},
           required_observations=['helper_bg','native_bg','K','Zc','parity'],required_oracle_ids=['PARITY_ROW_ZERO','BG_THRESHOLD'],gpu_budget_seconds=120,tb_budget=0),
      dict(experiment_id='BG-DECODER',anomaly_id='BG-R067',hypothesis_ids=['H-BG-DECODER-SLICE'],
           action='INDEPENDENT_SDK_PROBE',parameters={'a':3824,'rate':0.67,'seed':382468,'scope':'component_not_scheduled_tb'},
           required_observations=['raw_decoded','wrapper_output','payload','crc'],required_oracle_ids=['DECODER_SLICE','PAYLOAD_CRC'],gpu_budget_seconds=90,tb_budget=1),
      dict(experiment_id='NOISE-NUMERIC',anomaly_id='NOISE-VARIANCE',hypothesis_ids=['H-NOISE-LLR-SCALING','H-NOISE-NUMERICAL-STABILITY'],
           action='PAIRED_CONTROL',parameters={'mcs':4,'num_prbs':32,'snr_db':20.0,'offset_db':36.0,'samples':8,'seed':230100},
           required_observations=['iq_hash','clean_repeat_llr','biased_llr','crc','payload'],required_oracle_ids=['PAIRED_LLR_DIFFERENCE','PAYLOAD_CRC'],gpu_budget_seconds=90,tb_budget=8),
      dict(experiment_id='NOISE-STAT',anomaly_id='NOISE-VARIANCE',hypothesis_ids=['H-NOISE-BLER-IMPACT','H-NOISE-NO-DETECTABLE-IMPACT'],
           action='STATISTICAL_CONFIRMATION',parameters={'mcs':4,'num_prbs':32,'snr_db':-3.5,'offset_db':36.0,'samples':64,'seed':231000,'alpha':0.05},
           required_observations=['paired_errors','discordant_counts','paired_ci','mcnemar_exact'],required_oracle_ids=['EXACT_MCNEMAR','PAYLOAD_CRC'],gpu_budget_seconds=180,tb_budget=64),
      dict(experiment_id='HARNESS-AUDIT',anomaly_id='HARNESS-CANDIDATE-ID',hypothesis_ids=['H-HARNESS'],
           action='HOST_CALL_PATH_AUDIT',parameters={'scope':'recorded_prior_smoke_and_current_call_path'},
           required_observations=['documented_failure','traceback_availability','corrected_call_path'],required_oracle_ids=['HARNESS_CALL_PATH'],gpu_budget_seconds=0,tb_budget=0),
    ]
    return {v['experiment_id']:DiagnosticExperiment.model_validate(v).model_dump() for v in values}


def validate_experiment(raw, *, remaining_gpu=600, remaining_tb=128):
    item=DiagnosticExperiment.model_validate(raw).model_dump()
    known=catalog().get(item['experiment_id'])
    if not known or item != known: raise ValueError('Experiment outside fixed approved catalog')
    if not set(item['required_oracle_ids']) <= ORACLES: raise ValueError('Unknown oracle')
    if item['gpu_budget_seconds']>remaining_gpu or item['tb_budget']>remaining_tb:
        raise ValueError('Budget exceeded')
    return item
