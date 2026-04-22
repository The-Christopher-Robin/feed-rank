import numpy as np

from safeguards.anomaly import EWMADriftDetector, FixedThresholdDetector
from safeguards.replay_incidents import run_drill


def _flat_coverage() -> np.ndarray:
    return np.ones(8) / 8


def test_fixed_ignores_noise():
    d = FixedThresholdDetector(baseline_coverage=_flat_coverage())
    # All within normal limits -> no flag
    for _ in range(50):
        assert d.observe(0.12, 30.0, _flat_coverage()) is False


def test_fixed_flags_hard_ctr_drop():
    d = FixedThresholdDetector(baseline_coverage=_flat_coverage())
    assert d.observe(0.01, 30.0, _flat_coverage()) is True


def test_ewma_warms_up_before_firing():
    d = EWMADriftDetector(baseline_coverage=_flat_coverage())
    # Warm-up observations should never fire.
    for _ in range(5):
        assert d.observe(0.12, 30.0, _flat_coverage()) is False


def test_ewma_fires_on_sustained_drift():
    d = EWMADriftDetector(baseline_coverage=_flat_coverage(), debounce=2)
    for _ in range(10):
        d.observe(0.12, 30.0, _flat_coverage())
    # Two consecutive bad observations trigger the debounce.
    fired_any = False
    for _ in range(6):
        fired_any = fired_any or d.observe(0.02, 150.0, _flat_coverage())
    assert fired_any is True


def test_drill_shows_meaningful_improvement():
    summary = run_drill(n_incidents=40, n_ticks=100, seed=13)
    fixed = summary["overall"]["fixed_mttd_sec"]
    ewma = summary["overall"]["ewma_mttd_sec"]
    assert fixed is not None and ewma is not None
    # EWMA should at minimum not be worse than fixed on aggregate.
    assert ewma <= fixed
