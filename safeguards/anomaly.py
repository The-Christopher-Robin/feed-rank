"""Drift + outlier detectors used to guard online-training releases.

Three signals are monitored in lockstep:

* CTR drop -- exponentially weighted mean is compared to a trailing window.
* p95 latency spike -- same EWMA treatment over the serving-side histogram.
* Candidate-coverage drift -- KL divergence between today's served
  top-K distribution and yesterday's baseline; catches the case where a
  broken model collapses onto a narrow slice of items.

The simple fixed-threshold baseline in ``FixedThresholdDetector`` is what
most teams ship first; ``EWMADriftDetector`` is the replacement and is what
the replay-incidents drill shows a meaningful MTTD improvement for.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class Detector(Protocol):
    def observe(self, ctr: float, p95_ms: float, coverage_hist: np.ndarray) -> bool: ...
    def reset(self) -> None: ...


@dataclass
class FixedThresholdDetector:
    """Baseline: flag when CTR falls below X, p95 rises above Y, or coverage
    KL goes above Z. No memory, no smoothing."""
    ctr_floor: float = 0.08
    p95_ceiling_ms: float = 80.0
    coverage_kl_ceiling: float = 0.25
    baseline_coverage: np.ndarray | None = None

    def observe(self, ctr: float, p95_ms: float, coverage_hist: np.ndarray) -> bool:
        if ctr < self.ctr_floor:
            return True
        if p95_ms > self.p95_ceiling_ms:
            return True
        if self.baseline_coverage is None:
            return False
        if _kl(coverage_hist, self.baseline_coverage) > self.coverage_kl_ceiling:
            return True
        return False

    def reset(self) -> None:
        pass


@dataclass
class EWMADriftDetector:
    """Exponentially-weighted baseline with a per-signal z-score. Flags when
    any of the three signals stays 3+ stdev away from its short-term mean for
    two consecutive observations (debounce).

    The first ``warmup`` observations are collected raw and used to seed the
    mean/variance; feeding a prior with an inflated ``var=1`` makes the z-score
    insensitive to realistic regressions (e.g. CTR 12% -> 2%).
    """
    alpha: float = 0.25
    z: float = 3.0
    debounce: int = 2
    warmup: int = 5
    baseline_coverage: np.ndarray | None = None

    _ctr_mu: float = 0.0
    _ctr_var: float = 1.0
    _p95_mu: float = 0.0
    _p95_var: float = 1.0
    _cov_mu: float = 0.0
    _cov_var: float = 1.0
    _consec: int = 0
    _warm: int = 0
    _seed_ctr: list = field(default_factory=list)
    _seed_p95: list = field(default_factory=list)
    _seed_cov: list = field(default_factory=list)

    def observe(self, ctr: float, p95_ms: float, coverage_hist: np.ndarray) -> bool:
        kl = _kl(coverage_hist, self.baseline_coverage) if self.baseline_coverage is not None else 0.0
        if self._warm < self.warmup:
            self._seed_ctr.append(ctr)
            self._seed_p95.append(p95_ms)
            self._seed_cov.append(kl)
            self._warm += 1
            if self._warm == self.warmup:
                self._ctr_mu, self._ctr_var = _seed_stats(self._seed_ctr)
                self._p95_mu, self._p95_var = _seed_stats(self._seed_p95)
                self._cov_mu, self._cov_var = _seed_stats(self._seed_cov)
            return False

        flags = [
            _zscore(ctr, self._ctr_mu, self._ctr_var) < -self.z,
            _zscore(p95_ms, self._p95_mu, self._p95_var) > self.z,
        ]
        if self.baseline_coverage is not None:
            flags.append(_zscore(kl, self._cov_mu, self._cov_var) > self.z)

        anomaly = any(flags)
        # Freeze stats while the detector is firing so a single large outlier
        # doesn't poison the baseline and mask the follow-up observations that
        # drive the debounce counter.
        if not anomaly:
            self._update("_ctr", ctr)
            self._update("_p95", p95_ms)
            self._update("_cov", kl)
            self._consec = 0
        else:
            self._consec += 1
        return self._consec >= self.debounce

    def reset(self) -> None:
        self._warm = 0
        self._consec = 0
        self._seed_ctr = []
        self._seed_p95 = []
        self._seed_cov = []

    def _update(self, prefix: str, x: float) -> None:
        mu = getattr(self, f"{prefix}_mu")
        var = getattr(self, f"{prefix}_var")
        new_mu = (1 - self.alpha) * mu + self.alpha * x
        new_var = (1 - self.alpha) * (var + self.alpha * (x - mu) ** 2)
        setattr(self, f"{prefix}_mu", new_mu)
        setattr(self, f"{prefix}_var", max(new_var, 1e-6))


def _zscore(x: float, mu: float, var: float) -> float:
    return (x - mu) / (var ** 0.5 + 1e-9)


def _seed_stats(xs: list[float]) -> tuple[float, float]:
    arr = np.asarray(xs, dtype=np.float64)
    mu = float(arr.mean())
    # Use a floor so a perfectly-constant warmup window doesn't produce
    # a zero stdev that makes every subsequent observation fire.
    var = float(max(arr.var(ddof=0), 1e-4 * max(abs(mu), 1.0) ** 2, 1e-9))
    return mu, var


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64) + 1e-9
    q = np.asarray(q, dtype=np.float64) + 1e-9
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))
