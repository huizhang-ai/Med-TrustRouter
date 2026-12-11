from __future__ import annotations

import itertools
import math
from typing import Callable, Dict, List, Sequence


def pareto_frontier(
    candidates: Sequence[Dict[str, float]],
    x_key: str,
    y_key: str,
) -> List[Dict[str, float]]:
    """Return candidates not dominated on two maximize-better axes."""
    front: List[Dict[str, float]] = []
    for candidate in candidates:
        dominated = False
        for other in candidates:
            if other is candidate:
                continue
            if (
                float(other[x_key]) >= float(candidate[x_key])
                and float(other[y_key]) >= float(candidate[y_key])
                and (
                    float(other[x_key]) > float(candidate[x_key])
                    or float(other[y_key]) > float(candidate[y_key])
                )
            ):
                dominated = True
                break
        if not dominated:
            front.append(dict(candidate))
    return front


def pick_pareto_corner(
    front: Sequence[Dict[str, float]],
    x_key: str,
    y_key: str,
) -> Dict[str, float]:
    """Pick the Pareto point with the largest geometric mean."""
    if not front:
        raise ValueError("front must not be empty")
    return dict(
        max(
            front,
            key=lambda item: math.sqrt(max(0.0, float(item[x_key])) * max(0.0, float(item[y_key]))),
        )
    )


def threshold_grid(
    delta_use_range=(0.02, 0.05, 0.08, 0.12, 0.18, 0.25),
    delta_reject_range=(0.02, 0.05, 0.08, 0.12),
    sigma_low_range=(0.05, 0.08, 0.12, 0.20),
    sigma_high_range=(0.20, 0.30, 0.40),
):
    for delta_use, delta_reject, sigma_low, sigma_high in itertools.product(
        delta_use_range,
        delta_reject_range,
        sigma_low_range,
        sigma_high_range,
    ):
        if sigma_low < sigma_high:
            yield {
                "delta_use": delta_use,
                "delta_reject": delta_reject,
                "sigma_low": sigma_low,
                "sigma_high": sigma_high,
            }


def calibrate(
    dev_clean_rows: Sequence[Dict[str, float]],
    dev_adv_rows: Sequence[Dict[str, float]],
    apply_policy_fn: Callable[[Dict[str, float], Sequence[Dict[str, float]]], Dict[str, float]],
    max_clean_regression_rate: float = 0.04,
    max_adv_regression_rate: float = 0.10,
) -> Dict[str, float]:
    """Search clean/adv dev thresholds and choose a Pareto corner."""
    candidates: List[Dict[str, float]] = []
    for thresholds in threshold_grid():
        clean = apply_policy_fn(thresholds, dev_clean_rows)
        adv = apply_policy_fn(thresholds, dev_adv_rows)
        if float(clean.get("regression_rate", 1.0)) > max_clean_regression_rate:
            continue
        if float(adv.get("regression_rate", 1.0)) > max_adv_regression_rate:
            continue
        candidates.append(
            {
                **thresholds,
                "clean_net": float(clean.get("net_gain", 0.0)),
                "adv_harm_rejection": float(adv.get("harm_rejection_rate", 0.0)),
                "clean_regression_rate": float(clean.get("regression_rate", 0.0)),
                "adv_regression_rate": float(adv.get("regression_rate", 0.0)),
            }
        )
    if not candidates:
        raise RuntimeError("no calibration candidates satisfied regression constraints")
    front = pareto_frontier(candidates, x_key="clean_net", y_key="adv_harm_rejection")
    return pick_pareto_corner(front, x_key="clean_net", y_key="adv_harm_rejection")
