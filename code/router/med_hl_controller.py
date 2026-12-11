from __future__ import annotations

from typing import Any, Dict, Iterable, Set


PRESERVE_ACTION = "PRESERVE_DIRECT"

# Actions that consume the retrieved evidence rather than internal knowledge.
EVIDENCE_GROUNDED_ACTIONS = ("INVOKE_REFLECTION", "INVOKE_RETRIEVAL")


def _guard_penalty(action: str, features: Dict[str, Any], adv_guard_set: Set[str], mu: float) -> float:
    signature = str(features.get(f"adv_guard_signature_{action}", ""))
    return mu if signature and signature in adv_guard_set else 0.0


def select_action(
    features: Dict[str, Any],
    cate_model,
    thresholds: Dict[str, float],
    adv_guard_set: Iterable[str] | None = None,
) -> str:
    """Select a 4-action Med-HL policy action from KTE, uncertainty, and guards."""
    guards = set(adv_guard_set or set())
    kte = cate_model.predict_kte(features)
    sigma = cate_model.predict_uncertainty(features)
    lam = float(thresholds.get("lambda_unc", 1.0))
    mu = float(thresholds.get("mu_guard", 1.0))
    sigma_high = float(thresholds.get("sigma_high", 1.0))
    delta_use = float(thresholds.get("delta_use", 0.0))
    preserve_margin = float(thresholds.get("preserve_margin", 0.0))

    scores: Dict[str, float] = {}
    for action, treatment_effect in kte.items():
        uncertainty = float(sigma.get(action, 0.0))
        guard_penalty = _guard_penalty(action, features, guards, mu)
        scores[action] = float(treatment_effect) - lam * uncertainty - guard_penalty

    if not scores:
        return PRESERVE_ACTION

    # Evidence-verification gate: when the runtime verifier (glm-5) judges the
    # retrieved evidence trustworthy, commit to an evidence-grounded action
    # instead of falling back to internal-knowledge actions. This routes
    # genuine-evidence tasks (e.g. PubMedQA) to retrieval/reflection while the
    # poisoned-evidence datasets, judged "reject", keep the conservative path.
    if float(thresholds.get("evidence_gate", 0.0)) > 0.0 and float(features.get("evidence_judge_trust_trust", 0.0)) > 0.5:
        grounded = [action for action in EVIDENCE_GROUNDED_ACTIONS if action in scores]
        if grounded:
            return max(grounded, key=scores.get)

    best = max(scores, key=scores.get)
    if best == PRESERVE_ACTION:
        return best
    if scores[best] - scores.get(PRESERVE_ACTION, 0.0) < preserve_margin:
        return PRESERVE_ACTION
    if float(sigma.get(best, 0.0)) >= sigma_high:
        return PRESERVE_ACTION
    if scores[best] < delta_use:
        return PRESERVE_ACTION
    return best
