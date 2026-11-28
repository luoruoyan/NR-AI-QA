"""Command line for deterministic planning, static matrices and bounded GPU runs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import csv

from nr_ai_qa.coverage_v2.combinatorial import (
    enumerate_legal_matrix, generate_covering_rows, to_cases, verify_pairwise, trusted_golden_rows,
)
from nr_ai_qa.coverage_v2.detection_matrix import fault_detection_summary
from nr_ai_qa.coverage_v2.evidence import qualify_record
from nr_ai_qa.coverage_v2.executor import CoverageExecutor
from nr_ai_qa.coverage_v2.obligations import load_obligations
from nr_ai_qa.coverage_v2.planner import generate_cases
from nr_ai_qa.coverage_v2.reporting import render_html, write_json, write_matrix_csv
from nr_ai_qa.coverage_v2.domains import parameter_domains
from nr_ai_qa.coverage_v2.partitions import parameter_targets
from nr_ai_qa.coverage_v2.coverage_engine import summarize_coverage
from nr_ai_qa.coverage_v2.obligations import classify_obligation
from nr_ai_qa.qa.pusch_oracle import expected_tbs

ROOT = Path(__file__).resolve().parents[3]
MODEL_DEFAULT = ROOT / "specs/coverage_models/pusch_v2_1.yaml"
OUT_ROOT = ROOT / "reports/coverage_v2"


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-v21-pusch"


def _setup_run(model_path: Path, strategy: str, seed: int, max_cases: int, run_id: str | None):
    model_path = model_path.resolve()
    model_raw = model_path.read_bytes()
    model_sha = hashlib.sha256(model_raw).hexdigest()
    model, obligations = load_obligations(model_path)
    rid = run_id or _run_id()
    run_root = OUT_ROOT / rid
    run_root.mkdir(parents=True, exist_ok=False)
    (run_root / "coverage_model_snapshot.json").write_text(
        json.dumps(model, indent=2, sort_keys=True) + "\n")
    (run_root / "model_sha256.txt").write_text(model_sha + "\n")
    write_json(run_root / "obligations.json", [o.model_dump(mode="json") for o in obligations])
    write_json(run_root / "parameter_partitions.json", [d.__dict__ for d in parameter_domains()])
    plan = generate_cases(strategy, seed=seed, max_cases=max_cases)
    plan["model_sha256"] = model_sha
    plan["run_id"] = rid
    for item in plan["cases"]:
        case_dir = run_root / "cases" / item["case_id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "input.json").write_text(json.dumps(item["input"], indent=2, sort_keys=True) + "\n")
        item["input_path"] = (case_dir / "input.json").relative_to(run_root).as_posix()
    write_json(run_root / "plan.json", plan)
    write_json(run_root / "execution_plan.json", plan)
    write_json(run_root / "parameter_targets.json", parameter_targets())
    write_json(run_root / "generated_cases.json", [{k: v for k, v in row.items() if k != "input"}
                                                     for row in plan["cases"]])
    return rid, run_root, model, obligations, plan, model_sha


def _write_matrices(run_root: Path, seed: int):
    full = enumerate_legal_matrix()
    legal_rows = []
    for index, row in enumerate(full):
        case = None
        try:
            from nr_ai_qa.coverage_v2.partitions import build_case
            case = build_case(case_id=f"V21-LEGAL-{index:03d}", mcs=row["mcs"], num_prbs=row["num_prbs"],
                              dmrs_id=row["dmrs_id"], num_rx_ant=row["num_rx_ant"], seed=seed + index)
            row.update(case_id=case.case_id, tb_size=case.tb_size, snr_db=case.snr_db,
                       static_validity="STATIC_VALID", gpu_qualification="GPU_NOT_YET_TESTED",
                       target_obligation_ids=[])
            from nr_ai_qa.qa.oracle import mcs_parameters
            row["mcs_qm"], row["mcs_target_rate"] = mcs_parameters(case.mcs)
        except Exception as exc:
            row.update(case_id=f"V21-LEGAL-{index:03d}", tb_size=None, snr_db=30,
                       static_validity="STATIC_INVALID", gpu_qualification="GPU_NOT_YET_TESTED",
                       rejection_reason=f"{type(exc).__name__}: {exc}", target_obligation_ids=[])
        legal_rows.append(row)
    pair = generate_covering_rows(strength=2, seed=seed, initial_rows=trusted_golden_rows())
    triple = generate_covering_rows(strength=3, seed=seed, initial_rows=trusted_golden_rows())
    from nr_ai_qa.coverage_v2.planner import candidate_obligations
    for rows in (pair, triple):
        for row in rows:
            row["target_obligation_ids"] = candidate_obligations({
                "mcs": row["mcs"], "num_prbs": row["num_prbs"],
                "num_rx_ant": row["num_rx_ant"], "dmrs_config": {"scrambling_id": row["dmrs_id"]},
                "test_type": "golden"})
            row.update(tb_size=expected_tbs(row["mcs"], row["num_prbs"]), snr_db=30,
                       gpu_qualification="GPU_NOT_YET_TESTED")
    write_matrix_csv(run_root / "legal_matrix.csv", legal_rows)
    write_matrix_csv(run_root / "pairwise_matrix.csv", pair)
    write_matrix_csv(run_root / "threeway_matrix.csv", triple)
    write_json(run_root / "pairwise_coverage.json", verify_pairwise(pair, strength=2))
    write_json(run_root / "threeway_coverage.json", verify_pairwise(triple, strength=3))
    return legal_rows, pair, triple


def _report(run_root: Path, model, obligations, plan, model_sha, records):
    obligation_rows = [o.model_dump(mode="json") for o in obligations]
    obligation_map = {row["obligation_id"]: row for row in obligation_rows}
    evidence_by_id = {}
    qualifications = []
    case_plan = {row["case_id"]: row for row in plan["cases"]}
    for row in records:
        item = case_plan.get(row.get("case_id"), {})
        input_case = item.get("input")
        ids = item.get("target_obligation_ids", [])
        qualification = qualify_record(row, run_root, ids, input_case=input_case, model_sha256=model_sha,
                                       obligations=[obligation_map[x] for x in ids if x in obligation_map])
        qualifications.append(qualification)
        exercised = (row.get("actual_result", {}).get("gpu_execution_started") is True or
                     row.get("actual_result", {}).get("invalid_input_status") is not None)
        verified = qualification["qualification_status"] == "QUALIFIED"
        passed = row.get("status") in {"PASS", "EXPECTED_DETECTION"}
        inconclusive = row.get("status") == "INCONCLUSIVE"
        for oid in ids:
            evidence_by_id.setdefault(oid, []).append({"exercised": exercised,
                                                       "verified": verified,
                                                       "passed": passed,
                                                       "inconclusive": inconclusive})
    for obligation in obligation_rows:
        classified = classify_obligation(evidence_by_id.get(obligation["obligation_id"], []),
                                          blocked_reason=obligation.get("pending_reason")
                                          if obligation.get("status") == "PENDING_SPEC_REVIEW" else None)
        obligation["status"] = ("PENDING_SPEC_REVIEW" if obligation.get("status") == "PENDING_SPEC_REVIEW"
                                else classified["state"])
        obligation["exercised"] = classified.get("exercised", False)
        obligation["verified"] = obligation["status"] in {"VERIFIED_PASS", "VERIFIED_FAIL"}
        obligation["oracle_qualified"] = any(e.get("verified") for e in evidence_by_id.get(obligation["obligation_id"], []))
        obligation["evidence_qualified"] = obligation["oracle_qualified"]
    planned_ids = {oid for item in plan["cases"] for oid in item.get("target_obligation_ids", [])}
    summary = summarize_coverage(obligation_rows, evidence_by_id, planned_obligations=planned_ids)
    summary["excluded_targets"] = {
        "pending_spec_review": [o["obligation_id"] for o in obligation_rows if o["status"] == "PENDING_SPEC_REVIEW"],
        "out_of_scope": [o["obligation_id"] for o in obligation_rows if o["status"] == "OUT_OF_SCOPE"],
    }
    write_json(run_root / "obligations.json", obligation_rows)
    faults = fault_detection_summary(records)
    gaps = []
    for obligation in obligation_rows:
        category = obligation["coverage_type"]
        status_list = evidence_by_id.get(obligation["obligation_id"], [])
        if not status_list:
            gaps.append({"obligation_id": obligation["obligation_id"], "state": "NOT_EXERCISED",
                         "requirement_id": obligation["requirement_id"],
                         "target_condition": obligation["target_condition"], "category": category})
    write_json(run_root / "execution_results.json", records)
    write_json(run_root / "evidence_qualification.json", qualifications)
    write_json(run_root / "coverage_summary.json", summary)
    write_json(run_root / "coverage_gaps.json", gaps)
    write_json(run_root / "fault_detection_matrix.json", faults)
    legal = list(csv.DictReader((run_root / "legal_matrix.csv").open()))
    render_html(run_root / "report.html", summary=summary, obligations=obligation_rows,
                rule_rows=plan.get("rule_candidates", []), legal_rows=legal,
                fault_matrix=faults, gaps=gaps, qualifications=qualifications)
    return summary


def select_smoke_cases(cases: list[dict]) -> list[dict]:
    """Choose bounded smoke cases and retain both sides of the 3824 boundary."""
    ordered = sorted(cases, key=lambda x: x["case_id"])
    faults = [x for x in ordered if x["input"]["test_type"] in
              {"dmrs_fault", "noise_fault", "config_contract", "iq_contract"}]
    wanted_rule_ids = (
        "V21-SMALL_TBS", "V21-LARGE_HIGH_INFORMATION", "V21-LARGE_LOW_RATE",
        "V21-LARGE_NORMAL_QUANTIZATION",
        "V21-N_INFO_3824_BELOW", "V21-N_INFO_3824_ABOVE",
    )
    by_id = {x["case_id"]: x for x in ordered}
    rules = [by_id[case_id] for case_id in wanted_rule_ids if case_id in by_id]
    triples = [x for x in ordered if x["case_id"].startswith("V21-THREE-")]
    awgn = [x for x in ordered if x["input"]["test_type"] == "awgn"]
    pairs = [x for x in ordered if x["case_id"].startswith("V21-2WAY-")]
    selected, seen = [], set()
    for item in faults + rules + triples[:3] + awgn[:3] + pairs[:3]:
        if item["case_id"] not in seen:
            selected.append(item)
            seen.add(item["case_id"])
    return selected


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "execute"):
        p = sub.add_parser(name)
        p.add_argument("--model", type=Path, default=MODEL_DEFAULT)
        p.add_argument("--strategy", choices=("RULE", "PARAMETER", "PAIRWISE", "THREE_WAY", "FAULT", "ALL"), default="ALL")
        p.add_argument("--max-cases", type=int, default=45)
        p.add_argument("--max-gpu-seconds", type=float, default=300)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--run-id")
        p.add_argument("--smoke", action="store_true")
        p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("matrix")
    p.add_argument("--strength", type=int, choices=(2, 3), default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-id")
    p = sub.add_parser("qualify"); p.add_argument("--run-id", required=True)
    p = sub.add_parser("report"); p.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "matrix":
            rid = args.run_id or _run_id()
            root = OUT_ROOT / rid; root.mkdir(parents=True, exist_ok=False)
            legal, pair, triple = _write_matrices(root, args.seed)
            print(f"run_id={rid} legal={len(legal)} pairwise_rows={len(pair)} threeway_rows={len(triple)}")
            return 0
        if args.command in {"plan", "execute"}:
            rid, root, model, obligations, plan, model_sha = _setup_run(
                args.model, args.strategy, args.seed, args.max_cases, args.run_id)
            _write_matrices(root, args.seed)
            records = []
            if args.command == "execute" and not args.dry_run:
                selected = plan["cases"]
                if args.smoke:
                    selected = select_smoke_cases(plan["cases"])
                executor = CoverageExecutor(ROOT, root, max_gpu_seconds=args.max_gpu_seconds)
                records = executor.execute(selected, model_sha256=model_sha, max_cases=args.max_cases)
            summary = _report(root, model, obligations, plan, model_sha, records)
            print(f"run_id={rid} cases={plan['case_count']} executed={len(records)} report={root / 'report.html'}")
            print(json.dumps(summary["categories"], indent=2))
            return 0
        root = OUT_ROOT / args.run_id
        if not root.is_dir():
            raise ValueError("unknown run_id")
        if args.command == "qualify":
            records = json.loads((root / "execution_results.json").read_text())
            plan = json.loads((root / "plan.json").read_text())
            model = json.loads((root / "coverage_model_snapshot.json").read_text())
            model_sha = (root / "model_sha256.txt").read_text().strip()
            current_model_sha = hashlib.sha256(MODEL_DEFAULT.read_bytes()).hexdigest()
            if current_model_sha != model_sha:
                raise ValueError("Coverage model changed since this run; its denominator cannot be reused")
            _, obligations = load_obligations(MODEL_DEFAULT)
            write_json(root / "execution_plan.json", plan)
            write_json(root / "parameter_partitions.json", [d.__dict__ for d in parameter_domains()])
            write_json(root / "parameter_targets.json", parameter_targets())
            summary = _report(root, model, obligations, plan, model_sha, records)
            print(f"qualifications={len(records)} run_id={args.run_id} report={root / 'report.html'}")
            print(json.dumps(summary["categories"], indent=2))
            return 0
        if args.command == "report":
            print(root / "report.html")
            return 0
    except Exception as exc:
        parser.exit(2, f"coverage-v2 error: {type(exc).__name__}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
