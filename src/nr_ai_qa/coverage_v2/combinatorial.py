"""Deterministic constrained covering arrays with independent verification."""

from collections import defaultdict
from itertools import combinations, product
import random

from nr_ai_qa.coverage_v2.domains import (
    DMRS_IDS, MCS_PAIRWISE_VALUES, PRB_REPRESENTATIVES, RX_ANTENNAS,
    THREE_WAY_DMRS, THREE_WAY_MCS, THREE_WAY_PRB,
)
from nr_ai_qa.coverage_v2.partitions import build_case

FACTORS = ("mcs", "num_prbs", "dmrs_id", "num_rx_ant")
FACTOR_VALUES = {
    "mcs": MCS_PAIRWISE_VALUES, "num_prbs": PRB_REPRESENTATIVES,
    "dmrs_id": DMRS_IDS, "num_rx_ant": RX_ANTENNAS,
}
THREE_WAY_SCOPE = {"mcs": list(THREE_WAY_MCS), "num_prbs": list(THREE_WAY_PRB),
                   "dmrs_id": list(THREE_WAY_DMRS)}


def _valid(row: dict, constraints=()) -> tuple[bool, str | None]:
    if row["mcs"] not in FACTOR_VALUES["mcs"] or row["num_prbs"] not in FACTOR_VALUES["num_prbs"]:
        return False, "outside declared factor domain"
    if row["dmrs_id"] not in DMRS_IDS or row["num_rx_ant"] not in RX_ANTENNAS:
        return False, "outside SDK-supported DMRS or RX domain"
    for constraint in constraints:
        reason = constraint(row)
        if reason:
            return False, str(reason)
    return True, None


def enumerate_legal_matrix(constraints=()) -> list[dict]:
    rows = []
    for values in product(*(FACTOR_VALUES[name] for name in FACTORS)):
        row = dict(zip(FACTORS, values))
        valid, reason = _valid(row, constraints)
        row.update(static_validity="STATIC_VALID" if valid else "STATIC_INVALID", reason=reason)
        rows.append(row)
    return rows


def _pairs(row: dict, factor_names=FACTORS) -> set[tuple]:
    return {(a, row[a], b, row[b]) for a, b in combinations(factor_names, 2)}


def pairwise_targets(rows: list[dict] | None = None) -> set[tuple]:
    """Independently enumerate all pairs extendable to a valid complete row."""
    rows = enumerate_legal_matrix() if rows is None else rows
    targets = set()
    for row in rows:
        if row.get("static_validity", "STATIC_VALID") == "STATIC_VALID":
            targets.update(_pairs(row))
    return targets


def _triples(row: dict) -> set[tuple]:
    names = ("mcs", "num_prbs", "dmrs_id")
    if any(row[name] not in THREE_WAY_SCOPE[name] for name in names):
        return set()
    return {(a, row[a], b, row[b], c, row[c]) for a, b, c in combinations(names, 3)}


def trusted_golden_rows() -> list[dict]:
    """Seed the covering array with the already-qualified Stage 2 P01 allocation."""
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    profiles = yaml.safe_load((root / "configs/pusch_profiles.yaml").read_text())
    golden = profiles["defaults"] | profiles["cases"]["P01-GOLDEN"]
    return [{"mcs": golden["mcs"], "num_prbs": golden["num_prbs"],
             "dmrs_id": golden["dmrs_config"]["scrambling_id"],
             "num_rx_ant": golden.get("num_rx_ant", 2)}]


def threeway_targets(rows: list[dict] | None = None) -> set[tuple]:
    rows = enumerate_legal_matrix() if rows is None else rows
    targets = set()
    for row in rows:
        if row.get("static_validity", "STATIC_VALID") == "STATIC_VALID":
            targets.update(_triples(row))
    return targets


def _greedy(rows: list[dict], target: set[tuple], coverage_fn, rng: random.Random,
            max_rows: int | None = None) -> list[dict]:
    remaining = set(target)
    candidates = [r for r in rows if r.get("static_validity", "STATIC_VALID") == "STATIC_VALID"]
    tie = {tuple(r[k] for k in FACTORS): rng.random() for r in candidates}
    selected = []
    while remaining and candidates and (max_rows is None or len(selected) < max_rows):
        scored = [(len(coverage_fn(r) & remaining), tie[tuple(r[k] for k in FACTORS)], r)
                  for r in candidates]
        gain, _, row = max(scored, key=lambda x: (x[0], -x[1]))
        if gain <= 0:
            break
        selected.append(row)
        remaining -= coverage_fn(row)
        candidates.remove(row)
    return selected


def generate_covering_rows(*, strength: int = 2, seed: int = 0, max_rows: int | None = None,
                           constraints=(), initial_rows: list[dict] | None = None) -> list[dict]:
    if strength not in (2, 3):
        raise ValueError("strength must be 2 or 3")
    matrix = enumerate_legal_matrix(constraints)
    valid = [r for r in matrix if r["static_validity"] == "STATIC_VALID"]
    rng = random.Random(seed)
    pair_target = pairwise_targets(matrix)
    selected = []
    if initial_rows:
        for initial in initial_rows:
            row = {k: initial[k] for k in FACTORS}
            ok, reason = _valid(row, constraints)
            if not ok:
                raise ValueError(f"initial row is not legal: {reason}")
            if not any(all(existing[k] == row[k] for k in FACTORS) for existing in selected):
                row.update(static_validity="STATIC_VALID", reason=None)
                selected.append(row)
    pair_seen = set().union(*(_pairs(r) for r in selected)) if selected else set()
    selected.extend(_greedy([r for r in valid if r not in selected], pair_target - pair_seen,
                            lambda r: _pairs(r), rng,
                            None if max_rows is None else max(0, max_rows - len(selected))))
    if strength == 3 and (max_rows is None or len(selected) < max_rows):
        triple_target = threeway_targets(matrix)
        already = set().union(*(_triples(r) for r in selected)) if selected else set()
        rest = [r for r in valid if r not in selected]
        selected.extend(_greedy(rest, triple_target - already, lambda r: _triples(r), rng,
                                 None if max_rows is None else max_rows - len(selected)))
    emitted = set()
    result = []
    pairs_seen, triples_seen = set(), set()
    for index, row in enumerate(selected):
        key = tuple(row[k] for k in FACTORS)
        if key in emitted:
            continue
        emitted.add(key)
        new_pairs = _pairs(row) - pairs_seen
        new_triples = _triples(row) - triples_seen
        pairs_seen.update(new_pairs)
        triples_seen.update(new_triples)
        result.append(row | {"new_pair_count": len(new_pairs), "new_triple_count": len(new_triples),
                             "target_obligation_ids": _target_ids(row, strength),
                             "case_id": f"V21-{strength}WAY-{index:03d}"})
    return result


def generate_combined_rows(*, seed=0, constraints=(), initial_rows=None):
    """Extend pairwise rows only for missing triples, then remove redundant rows."""
    initial_rows = initial_rows or []
    pair = generate_covering_rows(strength=2, seed=seed, constraints=constraints,
                                  initial_rows=initial_rows)
    selected = generate_covering_rows(strength=3, seed=seed, constraints=constraints,
                                      initial_rows=initial_rows)
    before = len(selected)
    protected = {tuple(r[k] for k in FACTORS) for r in initial_rows}
    for row in list(reversed(selected)):
        if tuple(row[k] for k in FACTORS) in protected:
            continue
        trial = [x for x in selected if x is not row]
        if not verify_pairwise(trial, strength=2, constraints=constraints)["uncovered"] and not verify_pairwise(trial, strength=3, constraints=constraints)["uncovered"]:
            selected = trial
    return selected, {"initial_pairwise_rows": len(pair), "combined_before_pruning": before,
                      "combined_after_pruning": len(selected), "redundant_rows_removed": before-len(selected)}


def _target_ids(row: dict, strength: int) -> list[str]:
    ids = [f"PAIR-{a}-{row[a]}__{b}-{row[b]}" for a, b in combinations(FACTORS, 2)]
    if strength == 3:
        ids.extend(f"TRIPLE-{row['mcs']}-{row['num_prbs']}-{row['dmrs_id']}" for _ in [0]
                   if _triples(row))
    return ids


def to_cases(rows: list[dict], *, seed: int = 4100):
    cases = []
    for index, row in enumerate(rows):
        cases.append(build_case(case_id=row["case_id"], mcs=row["mcs"], num_prbs=row["num_prbs"],
                                dmrs_id=row["dmrs_id"], num_rx_ant=row["num_rx_ant"],
                                seed=seed + index))
    return cases


def verify_pairwise(rows: list[dict], *, strength: int = 2, constraints=()) -> dict:
    """Recompute target and hit sets from raw row fields; no generator cache is accepted."""
    legal_matrix = enumerate_legal_matrix(constraints)
    pair_target = pairwise_targets(legal_matrix)
    if strength == 2:
        targets = pair_target
        observed = set()
        for row in rows:
            valid, _ = _valid({k: row[k] for k in FACTORS}, constraints)
            if valid:
                observed.update(_pairs(row))
        scope = {k: list(FACTOR_VALUES[k]) for k in FACTORS}
    elif strength == 3:
        targets = threeway_targets(legal_matrix)
        observed = set()
        for row in rows:
            valid, _ = _valid({k: row[k] for k in FACTORS}, constraints)
            if valid:
                observed.update(_triples(row))
        scope = THREE_WAY_SCOPE
    else:
        raise ValueError("strength must be 2 or 3")
    return {"strength": strength, "scope": scope, "target_count": len(targets),
            "covered_count": len(targets & observed),
            "uncovered": [list(x) for x in sorted(targets - observed)],
            "excluded_pair_count": 60 - len(pair_target) if strength == 2 else None}


def row_case(row: dict, seed: int = 4100):
    return build_case(case_id=row.get("case_id", "V21-GENERATED"), mcs=row["mcs"],
                      num_prbs=row["num_prbs"], dmrs_id=row["dmrs_id"],
                      num_rx_ant=row["num_rx_ant"], seed=seed)
