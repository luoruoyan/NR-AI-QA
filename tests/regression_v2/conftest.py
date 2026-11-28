"""Explicit separation of portable unit fixtures and server-evidence integration."""
import pytest

HISTORICAL={
 'test_bg_observations_become_separate_unapproved_assets',
 'test_candidate_import_preserves_review_boundary','test_review_binds_revision_and_incomplete_evidence',
 'test_review_file_must_bind_current_candidate','test_child_review_is_independent_and_evidence_bound',
 'test_review_history_persists_explicit_fixture_and_rejects_duplicates',
 'test_actual_recorded_pair_is_requalified_before_planning','test_old_partial_runtime_baseline_is_not_requalified',
}

def pytest_collection_modifyitems(items):
    for item in items:
        if 'tests/regression_v2/' in str(item.fspath) and item.originalname in HISTORICAL:
            item.add_marker(pytest.mark.historical_evidence)
