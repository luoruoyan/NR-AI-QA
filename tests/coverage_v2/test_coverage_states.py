from nr_ai_qa.coverage_v2.models import ObligationState
from nr_ai_qa.coverage_v2.obligations import classify_obligation


def test_unexecuted_and_unqualified_are_distinct():
    assert classify_obligation([])["state"] == ObligationState.NOT_EXERCISED.value
    assert classify_obligation([{"exercised": True, "verified": False}])["state"] == \
        ObligationState.EXERCISED_UNQUALIFIED.value


def test_verified_pass_and_fail_are_distinct():
    assert classify_obligation([{"exercised": True, "verified": True, "passed": True}])["state"] == \
        ObligationState.VERIFIED_PASS.value
    assert classify_obligation([{"exercised": True, "verified": True, "passed": False}])["state"] == \
        ObligationState.VERIFIED_FAIL.value


def test_blocked_and_inconclusive_targets_remain_in_denominator():
    assert classify_obligation([], blocked_reason="unsupported SDK configuration")["state"] == \
        ObligationState.BLOCKED.value
    assert classify_obligation([{"exercised": True, "inconclusive": True}])["state"] == \
        ObligationState.INCONCLUSIVE.value
