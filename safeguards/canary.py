"""Canary rollout controller.

Promotes a candidate checkpoint in small traffic steps, watches anomaly
signals at each step via ``anomaly.Detector``, and either:

* fully promotes the candidate to ``latest.json`` once the top step holds
  clean for ``hold_seconds``; or
* rolls back (restores the previous ``latest.json`` pointer) the instant
  the detector fires.

The dial itself (``set_canary_fraction``) is a function the caller wires
to either the gRPC server's ``SetCanaryFraction`` or an env-var write for
demos. The important bit is the state machine, which is what the replay
drill exercises.
"""
from __future__ import annotations

import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .anomaly import Detector

log = logging.getLogger("canary")

DEFAULT_STEPS = [0.01, 0.05, 0.25, 0.50, 1.0]


@dataclass
class CanaryConfig:
    latest_path: str = "../data/checkpoints/latest.json"
    candidate_path: str = "../data/checkpoints/candidate.json"
    backup_path: str = "../data/checkpoints/previous.json"
    steps: list[float] = field(default_factory=lambda: list(DEFAULT_STEPS))
    hold_seconds: int = 60
    per_step_checks: int = 3


@dataclass
class Metrics:
    ctr: float
    p95_ms: float
    coverage_hist: np.ndarray


MetricSource = Callable[[], Metrics]
TrafficDial = Callable[[float], None]


@dataclass
class CanaryController:
    cfg: CanaryConfig
    detector: Detector
    metric_source: MetricSource
    set_traffic: TrafficDial
    sleep: Callable[[float], None] = time.sleep

    def run_once(self) -> str:
        if not os.path.exists(self.cfg.candidate_path):
            log.info("no candidate to promote at %s", self.cfg.candidate_path)
            return "idle"

        self.detector.reset()
        for step in self.cfg.steps:
            self.set_traffic(step)
            log.info("canary step=%.2f", step)
            ok = self._hold(step)
            if not ok:
                self.rollback()
                return "rolled_back"

        self._promote()
        return "promoted"

    def _hold(self, step: float) -> bool:
        n = self.cfg.per_step_checks
        wait = max(self.cfg.hold_seconds // max(n, 1), 1)
        for _ in range(n):
            m = self.metric_source()
            if self.detector.observe(m.ctr, m.p95_ms, m.coverage_hist):
                log.warning(
                    "anomaly detected at step=%.2f ctr=%.3f p95=%.1fms",
                    step, m.ctr, m.p95_ms,
                )
                return False
            self.sleep(wait)
        return True

    def _promote(self) -> None:
        if os.path.exists(self.cfg.latest_path):
            os.makedirs(os.path.dirname(self.cfg.backup_path), exist_ok=True)
            shutil.copy2(self.cfg.latest_path, self.cfg.backup_path)
        shutil.move(self.cfg.candidate_path, self.cfg.latest_path)
        self.set_traffic(1.0)
        log.info("promoted candidate to %s", self.cfg.latest_path)

    def rollback(self) -> None:
        self.set_traffic(0.0)
        if os.path.exists(self.cfg.backup_path):
            shutil.copy2(self.cfg.backup_path, self.cfg.latest_path)
            log.warning("rolled back to %s", self.cfg.backup_path)


def run_from_metric_log(
    controller: CanaryController,
    metrics_log: Iterable[Metrics],
) -> str:
    """Used by the replay drill and the test suite: drive the controller
    from a pre-recorded metrics iterator instead of a live source."""
    it = iter(metrics_log)

    def src() -> Metrics:
        try:
            return next(it)
        except StopIteration:
            raise RuntimeError("metric log exhausted")

    controller.metric_source = src
    return controller.run_once()
