"""Evidence level qualification and obligation-level state evaluation."""

from nr_ai_qa.coverage_v2.obligations import classify_obligation


def qualify_statistical(actual: dict, *, minimum_samples: int = 64,
                        maximum_ci_width: float = 0.28) -> dict:
    ci = actual.get("bler_ci95_wilson")
    checks = {
        "sample_count": actual.get("samples", 0) >= minimum_samples,
        "bler_present": isinstance(actual.get("bler"), (int, float)),
        "confidence_interval": isinstance(ci, list) and len(ci) == 2 and ci[0] <= ci[1],
        "seed_present": actual.get("seed") is not None,
        "snr_definition": bool(actual.get("snr_definition")),
    }
    if checks["confidence_interval"]:
        checks["precision"] = ci[1] - ci[0] <= maximum_ci_width
    adequate = all(checks.values())
    return {"status": "MEASUREMENT_ADEQUATE" if adequate else "INCONCLUSIVE",
            "performance_pass": None, "checks": checks,
            "reason": "No independent performance acceptance threshold is declared."}


def evaluate_evidence_for_obligation(qualification: dict, *, exercised: bool,
                                     oracle_pass: bool | None, blocked_reason: str | None = None,
                                     inconclusive: bool = False) -> dict:
    if blocked_reason:
        return classify_obligation([], blocked_reason)
    verified = bool(qualification.get("execution_valid") and qualification.get("observation_valid")
                    and qualification.get("oracle_qualified"))
    if inconclusive or qualification.get("statistically_adequate") is False:
        return classify_obligation([{"exercised": exercised, "verified": False, "inconclusive": True}])
    return classify_obligation([{"exercised": exercised, "verified": verified,
                                 "passed": oracle_pass}])
