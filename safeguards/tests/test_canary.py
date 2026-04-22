import os
from pathlib import Path

import numpy as np

from safeguards.anomaly import EWMADriftDetector
from safeguards.canary import CanaryConfig, CanaryController, Metrics, run_from_metric_log


def _write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload)


def _healthy_stream(n: int):
    for _ in range(n):
        yield Metrics(ctr=0.12, p95_ms=30.0, coverage_hist=np.ones(8) / 8)


def _bad_stream(n: int):
    # First few are healthy (warm-up), then CTR tanks.
    for _ in range(6):
        yield Metrics(ctr=0.12, p95_ms=30.0, coverage_hist=np.ones(8) / 8)
    for _ in range(n):
        yield Metrics(ctr=0.02, p95_ms=30.0, coverage_hist=np.ones(8) / 8)


def test_promote_on_clean_run(tmp_path):
    latest = tmp_path / "latest.json"
    cand = tmp_path / "candidate.json"
    backup = tmp_path / "previous.json"
    _write(latest, '{"version":"old"}')
    _write(cand, '{"version":"new"}')

    traffic = []
    ctrl = CanaryController(
        cfg=CanaryConfig(
            latest_path=str(latest),
            candidate_path=str(cand),
            backup_path=str(backup),
            steps=[0.1, 0.5, 1.0],
            hold_seconds=0,
            per_step_checks=2,
        ),
        detector=EWMADriftDetector(baseline_coverage=np.ones(8) / 8),
        metric_source=lambda: Metrics(0.12, 30.0, np.ones(8) / 8),
        set_traffic=lambda f: traffic.append(f),
        sleep=lambda s: None,
    )
    result = run_from_metric_log(ctrl, _healthy_stream(20))
    assert result == "promoted"
    assert "1.0" in str(traffic[-1]) or traffic[-1] == 1.0
    assert os.path.exists(latest)
    assert not os.path.exists(cand)  # moved into latest
    assert os.path.exists(backup)


def test_rollback_on_bad_metrics(tmp_path):
    latest = tmp_path / "latest.json"
    cand = tmp_path / "candidate.json"
    backup = tmp_path / "previous.json"
    _write(latest, '{"version":"old"}')
    _write(cand, '{"version":"broken"}')

    traffic = []
    ctrl = CanaryController(
        cfg=CanaryConfig(
            latest_path=str(latest),
            candidate_path=str(cand),
            backup_path=str(backup),
            steps=[0.1, 0.5, 1.0],
            hold_seconds=0,
            per_step_checks=6,
        ),
        detector=EWMADriftDetector(baseline_coverage=np.ones(8) / 8, debounce=2),
        metric_source=lambda: Metrics(0.02, 30.0, np.ones(8) / 8),
        set_traffic=lambda f: traffic.append(f),
        sleep=lambda s: None,
    )
    result = run_from_metric_log(ctrl, _bad_stream(60))
    assert result == "rolled_back"
    assert traffic[-1] == 0.0
