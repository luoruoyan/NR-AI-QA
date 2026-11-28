"""Bounded subprocess bridge to the existing offline GPU container runner."""

import json
import os
from pathlib import Path
import subprocess
import time

from nr_ai_qa.coverage_v2.evidence import canonical_sha256


class CoverageExecutor:
    def __init__(self, project_root: Path, run_root: Path, *, timeout_seconds: int = 120,
                 max_gpu_seconds: float = 300):
        self.root = Path(project_root).resolve()
        self.run_root = Path(run_root).resolve()
        self.timeout_seconds = timeout_seconds
        self.max_gpu_seconds = max_gpu_seconds

    def execute(self, cases: list[dict], *, model_sha256: str, max_cases: int = 45) -> list[dict]:
        if len(cases) > max_cases:
            raise ValueError("case count exceeds configured execution budget")
        total, records = 0.0, []
        for plan in cases:
            case = plan.get("input", plan)
            if total >= self.max_gpu_seconds:
                records.append({"case_id": case["case_id"], "status": "BLOCKED",
                                "error_class": "GPU_BUDGET_EXHAUSTED", "actual_result": {}})
                continue
            case_dir = self.run_root / "cases" / case["case_id"]
            case_dir.mkdir(parents=True, exist_ok=True)
            input_path = case_dir / "input.json"
            input_path.write_text(json.dumps(case, sort_keys=True, separators=(",", ":")) + "\n")
            relative_input = input_path.relative_to(self.root / "reports").as_posix()
            relative_out = (case_dir / "runner").relative_to(self.root / "reports").as_posix()
            argv = ["scripts/run_qa_container.sh", "-m", "nr_ai_qa.cli", "--json",
                    f"reports/{relative_input}", "--out", f"reports/{relative_out}"]
            log_path = case_dir / "container.log"
            start = time.monotonic()
            env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL") if k in os.environ}
            cidfile = case_dir / "container.cid"
            env["NRQA_CONTAINER_CIDFILE"] = str(cidfile)
            try:
                with log_path.open("w") as stream:
                    with subprocess.Popen(argv, cwd=self.root, env=env, stdout=stream,
                                          stderr=subprocess.STDOUT, start_new_session=True) as process:
                        try:
                            returncode = process.wait(timeout=min(self.timeout_seconds, self.max_gpu_seconds-total))
                        except (subprocess.TimeoutExpired, KeyboardInterrupt):
                            from nr_ai_qa.ai.gpu_execution import GpuExecutor
                            GpuExecutor._cancel(process, cidfile, stream, env)
                            raise
                elapsed = time.monotonic() - start
                total += elapsed
                report = case_dir / "runner" / "results.json"
                if not report.is_file():
                    records.append({"case_id": case["case_id"], "status": "ENVIRONMENT_ERROR",
                                    "error_class": "CONTAINER_NO_RESULT", "duration": elapsed,
                                    "log_path": str(log_path.relative_to(self.root)), "actual_result": {}})
                    continue
                row = json.loads(report.read_text())[0]
                binding = {"input_sha256": canonical_sha256(case), "model_sha256": model_sha256,
                           "obligation_ids": plan.get("target_obligation_ids", [])}
                row["v2_binding"] = binding
                row["container_returncode"] = returncode
                row["container_log_path"] = str(log_path.relative_to(self.root))
                # Bind the exact V2 input and model in the single-case evidence file.
                evidence = (case_dir / "runner" / row["evidence_path"]).resolve()
                if not evidence.is_relative_to((case_dir / "runner").resolve()):
                    raise ValueError("Container evidence escaped its case directory")
                evidence.write_text(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
                row["evidence_path"] = evidence.relative_to(self.run_root).as_posix()
                evidence.write_text(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
                records.append(row)
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - start
                total += elapsed
                records.append({"case_id": case["case_id"], "status": "ENVIRONMENT_ERROR",
                                "error_class": "GPU_TIMEOUT", "duration": elapsed, "actual_result": {}})
        return records
