"""Deterministic CSV/JSON/HTML artifacts for a coverage run."""

import csv
import html
import json
from pathlib import Path


MATRIX_FIELDS = ["case_id", "mcs", "num_prbs", "tb_size", "dmrs_id", "num_rx_ant", "snr_db",
                 "mcs_qm", "mcs_target_rate", "static_validity", "gpu_qualification", "target_obligation_ids",
                 "new_pair_count", "new_triple_count"]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def write_matrix_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MATRIX_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row | {"target_obligation_ids": ";".join(row.get("target_obligation_ids", [])),
                                   "gpu_qualification": row.get("gpu_qualification", "GPU_NOT_YET_TESTED")})


def render_html(path: Path, *, summary: dict, obligations: list[dict], rule_rows: list[dict],
                legal_rows: list[dict], fault_matrix: dict, gaps: list[dict], qualifications: list[dict]) -> None:
    sections = ["<!doctype html><html><head><meta charset='utf-8'><title>PUSCH V2.1 Coverage</title>",
                "<style>body{font:15px sans-serif;margin:2rem;color:#18212b}table{border-collapse:collapse;width:100%;margin:1rem 0}td,th{border:1px solid #ccd3da;padding:.35rem;text-align:left}th{background:#eef3f7}.bad{color:#9b1c1c}</style></head><body>",
                "<h1>NR-AI-QA PUSCH Coverage V2.1</h1>",
                "<p>Coverage applies only to the declared PUSCH test domain. It is not full 5G NR PUSCH conformance.</p>"]
    sections.append("<h2>Coverage summary</h2><table><tr><th>Category</th><th>Targets</th><th>Exercised</th><th>Verified pass</th><th>Verified fail</th><th>Inconclusive</th><th>Blocked</th><th>Verified ratio</th></tr>")
    for name, item in summary["categories"].items():
        sections.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in
            (name, item["target_count"], item["exercised_count"], item["verified_pass_count"],
             item["verified_fail_count"], item["inconclusive_count"], item["blocked_count"],
             item["verified_coverage"])) + "</tr>")
    sections.append("</table><h2>TBS rule search</h2><pre>" + html.escape(json.dumps(rule_rows, indent=2)) + "</pre>")
    sections.append(f"<h2>Legal matrix</h2><p>{len(legal_rows)} declared full rows</p><pre>" +
                    html.escape(json.dumps(legal_rows[:12], indent=2)) + "</pre>")
    sections.append("<h2>Fault detection matrix</h2><pre>" + html.escape(json.dumps(fault_matrix, indent=2)) + "</pre>")
    sections.append("<h2>Evidence qualification</h2><pre>" + html.escape(json.dumps(qualifications, indent=2)) + "</pre>")
    sections.append("<h2>Unsatisfied targets</h2><pre>" + html.escape(json.dumps(gaps, indent=2)) + "</pre>")
    sections.append("</body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sections), encoding="utf-8")
