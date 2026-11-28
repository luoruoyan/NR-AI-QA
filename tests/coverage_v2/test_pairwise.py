from nr_ai_qa.coverage_v2.combinatorial import (
    enumerate_legal_matrix, generate_covering_rows, pairwise_targets, verify_pairwise, trusted_golden_rows,
)


def test_full_declared_matrix_has_80_rows_and_60_pairs():
    assert len(enumerate_legal_matrix()) == 80
    assert len(pairwise_targets()) == 60


def test_pairwise_generator_independently_covers_all_targets():
    rows = generate_covering_rows(strength=2, seed=19)
    check = verify_pairwise(rows)
    assert check["uncovered"] == []
    assert check["covered_count"] == check["target_count"] == 60
    assert len(rows) < 80


def test_pairwise_verifier_detects_removed_unique_pair():
    rows = generate_covering_rows(strength=2)
    check = verify_pairwise(rows[:-1])
    assert check["uncovered"]


def test_pairwise_budget_reports_remaining_pairs():
    rows = generate_covering_rows(strength=2, max_rows=1)
    check = verify_pairwise(rows)
    assert check["uncovered"]


def test_seeded_generation_is_stable_and_constraint_is_preserved():
    constraint = lambda row: "excluded test constraint" if row["mcs"] == 0 and row["num_prbs"] == 1 else None
    a = generate_covering_rows(strength=2, seed=23, constraints=(constraint,))
    b = generate_covering_rows(strength=2, seed=23, constraints=(constraint,))
    assert a == b
    assert all(not (x["mcs"] == 0 and x["num_prbs"] == 1) for x in a)
    check = verify_pairwise(a, strength=2, constraints=(constraint,))
    assert check["uncovered"] == []
    assert check["excluded_pair_count"] > 0


def test_trusted_stage2_golden_is_retained_in_generated_array():
    golden = trusted_golden_rows()[0]
    rows = generate_covering_rows(strength=2, seed=31, initial_rows=[golden])
    assert any(all(row[k] == golden[k] for k in golden) for row in rows)
    assert verify_pairwise(rows)["uncovered"] == []


def test_threeway_target_is_limited_to_declared_subdomain():
    rows = generate_covering_rows(strength=3, seed=19)
    check = verify_pairwise(rows, strength=3)
    assert check["target_count"] == 18
    assert check["uncovered"] == []
    assert check["scope"] == {"mcs": [0, 4, 9], "num_prbs": [8, 32, 273], "dmrs_id": [41, 42]}
