"""Replay synthetic bad-release incidents against both the fixed-threshold
baseline and the EWMA drift detector. Reports mean time to detect for each.

Incidents are generated around a healthy baseline: most minutes look fine,
and then at some point the model starts regressing one of CTR, p95, or the
served-item distribution. We compare when each detector first flags the
problem to measure MTTD.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .anomaly import EWMADriftDetector, FixedThresholdDetector


@dataclass
class Tick:
    t_sec: int
    ctr: float
    p95_ms: float
    coverage: np.ndarray
    regressed: bool


def _synthetic_run(
    n_ticks: int,
    tick_seconds: int,
    regression_at: int,
    kind: str,
    rng: random.Random,
    n_cats: int = 8,
) -> tuple[list[Tick], np.ndarray]:
    base_cov = np.ones(n_cats, dtype=np.float64) / n_cats
    ticks: list[Tick] = []
    for i in range(n_ticks):
        ctr = 0.12 + rng.gauss(0, 0.008)
        p95 = 28.0 + rng.gauss(0, 3.0)
        cov = base_cov + np.array([rng.gauss(0, 0.01) for _ in range(n_cats)])
        cov = np.clip(cov, 1e-6, None)
        cov /= cov.sum()
        regressed = False
        if i >= regression_at:
            regressed = True
            if kind == "ctr":
                ctr -= 0.03 + rng.random() * 0.01
            elif kind == "latency":
                p95 += 40 + rng.random() * 15
            elif kind == "coverage":
                # collapse most of the traffic onto 2 categories
                collapse = np.zeros(n_cats)
                collapse[0] = 0.6; collapse[1] = 0.25
                collapse[2:] = 0.15 / max(n_cats - 2, 1)
                cov = collapse + np.array([rng.gauss(0, 0.01) for _ in range(n_cats)])
                cov = np.clip(cov, 1e-6, None); cov /= cov.sum()
        ticks.append(Tick(i * tick_seconds, ctr, p95, cov, regressed))
    return ticks, base_cov


def _mttd(ticks: list[Tick], detector, regression_at: int, tick_seconds: int) -> int | None:
    for t in ticks:
        fired = detector.observe(t.ctr, t.p95_ms, t.coverage)
        if fired and t.t_sec >= regression_at * tick_seconds:
            return t.t_sec - regression_at * tick_seconds
    return None


def run_drill(
    n_incidents: int = 60,
    n_ticks: int = 120,
    tick_seconds: int = 30,
    seed: int = 11,
) -> dict:
    rng = random.Random(seed)
    kinds = ["ctr", "latency", "coverage"]

    results = {k: {"fixed": [], "ewma": []} for k in kinds}
    detections = {k: {"fixed": 0, "ewma": 0} for k in kinds}

    for _ in range(n_incidents):
        kind = rng.choice(kinds)
        regression_at = rng.randint(n_ticks // 3, n_ticks // 2)
        ticks, base_cov = _synthetic_run(n_ticks, tick_seconds, regression_at, kind, rng)

        fixed = FixedThresholdDetector(baseline_coverage=base_cov)
        ewma = EWMADriftDetector(baseline_coverage=base_cov)

        mttd_fixed = _mttd(ticks, fixed, regression_at, tick_seconds)
        mttd_ewma = _mttd(ticks, ewma, regression_at, tick_seconds)

        if mttd_fixed is not None:
            results[kind]["fixed"].append(mttd_fixed); detections[kind]["fixed"] += 1
        if mttd_ewma is not None:
            results[kind]["ewma"].append(mttd_ewma); detections[kind]["ewma"] += 1

    summary: dict = {"by_kind": {}, "overall": {}}
    all_fixed, all_ewma = [], []
    for k in kinds:
        mf = float(np.mean(results[k]["fixed"])) if results[k]["fixed"] else None
        me = float(np.mean(results[k]["ewma"])) if results[k]["ewma"] else None
        summary["by_kind"][k] = {
            "fixed_mttd_sec": mf,
            "ewma_mttd_sec": me,
            "fixed_detect_rate": detections[k]["fixed"] / n_incidents,
            "ewma_detect_rate": detections[k]["ewma"] / n_incidents,
        }
        all_fixed.extend(results[k]["fixed"])
        all_ewma.extend(results[k]["ewma"])

    overall_fixed = float(np.mean(all_fixed)) if all_fixed else None
    overall_ewma = float(np.mean(all_ewma)) if all_ewma else None
    summary["overall"] = {
        "fixed_mttd_sec": overall_fixed,
        "ewma_mttd_sec": overall_ewma,
        "relative_improvement": (
            (overall_fixed - overall_ewma) / overall_fixed if overall_fixed and overall_ewma else None
        ),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--incidents", type=int, default=60)
    ap.add_argument("--ticks", type=int, default=120)
    ap.add_argument("--tick-seconds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    summary = run_drill(
        n_incidents=args.incidents,
        n_ticks=args.ticks,
        tick_seconds=args.tick_seconds,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
