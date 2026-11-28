from pathlib import Path
import pytest
from nr_ai_qa.investigation import runner


def test_missing_optional_diagnostic_is_explicit_and_does_not_start_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'run_probe', lambda *a, **kw: pytest.fail('probe must not start'))
    assert runner.diagnostic_availability(tmp_path)['status'] == 'DIAGNOSTIC_UNAVAILABLE'
    with pytest.raises(runner.DiagnosticUnavailable, match='DIAGNOSTIC_UNAVAILABLE'):
        runner.run_gpu(tmp_path, {}, 'round_01', 'BG-COMPONENT', 9999999999)
    assert not (tmp_path/'rounds').exists()


def test_present_optional_diagnostic_is_detected_without_importing_it(tmp_path):
    source = tmp_path/'src/nr_ai_qa/investigation/gpu_experiments.py'
    source.parent.mkdir(parents=True)
    source.write_text('raise RuntimeError("must not be imported during discovery")')
    assert runner.diagnostic_availability(tmp_path)['status'] == 'AVAILABLE'
