"""Typed coverage targets and per-obligation evidence states."""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CoverageType(str, Enum):
    RULE = "RULE"
    PARAMETER = "PARAMETER"
    PAIRWISE = "PAIRWISE"
    THREE_WAY = "THREE_WAY"
    FAULT_DETECTION = "FAULT_DETECTION"


class ObligationState(str, Enum):
    NOT_EXERCISED = "NOT_EXERCISED"
    EXERCISED_UNQUALIFIED = "EXERCISED_UNQUALIFIED"
    VERIFIED_PASS = "VERIFIED_PASS"
    VERIFIED_FAIL = "VERIFIED_FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"
    BLOCKED = "BLOCKED"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    PENDING_SPEC_REVIEW = "PENDING_SPEC_REVIEW"


class CoverageObligation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    obligation_id: str
    requirement_id: str
    category: Literal["3GPP_REQUIREMENT", "SDK_INTERFACE_CONTRACT", "TEST_ASSUMPTION"]
    specification: str
    version: str
    clause: str
    preconditions: list[str]
    coverage_type: CoverageType
    target_condition: dict[str, Any]
    applicable_domain: dict[str, Any]
    required_oracle_checks: list[str]
    evidence_policy_id: str
    priority: int = Field(ge=1, le=5)
    status: ObligationState = ObligationState.NOT_EXERCISED
    pending_reason: str | None = None


class EvidenceQualification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    obligation_ids: list[str]
    source_type: str
    execution_valid: bool
    observation_valid: bool
    oracle_qualified: bool
    statistically_adequate: bool | None = None
    detection_qualified: bool | None = None
    qualification_status: str
    failed_checks: list[str]
    supporting_evidence_paths: list[str]


class CoverageGain(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    target_obligations: list[str]
    predicted_new_obligations: list[str]
    estimated_execution_cost: float
    rejection_reason: str | None = None


def case_parameters(value: Any) -> dict:
    """Convert only the canonical PuschCase object to its strict JSON payload."""
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)
