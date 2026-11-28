"""Untrusted anomaly, hypothesis and experiment schemas."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, allow_inf_nan=False)


class AnomalyRecord(Strict):
    anomaly_id: str
    source_run_id: str
    case_id: str
    sut_module: str
    observation_type: str
    observed_values: dict
    expected_values: dict
    oracle_check_ids: list[str]
    evidence_ids: list[str] = Field(min_length=1)
    input_sha256: str
    sdk_commit: str
    model_sha256: str
    reproduction_status: str
    initial_classification: Literal['POTENTIAL_SDK_DEFECT','CONTROLLED_INJECTION','ORACLE_OR_TEST_DEFECT',
        'HARNESS_DEFECT','ENVIRONMENT_FAILURE','EXPECTED_CHANNEL_ERROR','STATISTICAL_UNCERTAINTY','UNRESOLVED']
    investigation_status: str


class Hypothesis(Strict):
    hypothesis_id: str
    anomaly_id: str
    statement: str
    affected_modules: list[str]
    supporting_evidence_ids: list[str] = []
    contradicting_evidence_ids: list[str] = []
    required_discriminating_tests: list[str]
    acceptance_criteria: str
    rejection_criteria: str
    status: Literal['PROPOSED','TESTABLE','SUPPORTED','REFUTED','INCONCLUSIVE','BLOCKED','NEEDS_HUMAN_REVIEW'] = 'PROPOSED'
    uncertainties: list[str] = []


class DiagnosticExperiment(Strict):
    experiment_id: str
    anomaly_id: str
    hypothesis_ids: list[str] = Field(min_length=1)
    action: Literal['REPLAY_EXACT','PARAMETER_BOUNDARY_SWEEP','INDEPENDENT_SDK_PROBE',
        'CROSS_PIPELINE_COMPARISON','PAIRED_CONTROL','NUMERICAL_REFERENCE','STATISTICAL_CONFIRMATION','HOST_CALL_PATH_AUDIT']
    parameters: dict
    required_observations: list[str] = Field(min_length=1)
    required_oracle_ids: list[str] = Field(min_length=1)
    gpu_budget_seconds: int = Field(ge=0,le=600)
    tb_budget: int = Field(ge=0,le=64)
