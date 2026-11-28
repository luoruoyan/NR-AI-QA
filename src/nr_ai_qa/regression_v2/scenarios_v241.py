"""Compatibility entry: diagnostics use the same admitted scenario workflow."""

def run(run_id,max_gpu_seconds=300):
    from nr_ai_qa.regression_v2.workflow_v241 import execute
    return execute(run_id,mode='deterministic',scenario='bg',provenance_policy='core-runtime',max_gpu_seconds=max_gpu_seconds)
