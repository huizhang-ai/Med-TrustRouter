"""Train and evaluate the 4-action Med-HL controller without API calls."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from router.adv_partition_calibration import calibrate, threshold_grid
from router.cate_features import build_cate_features
from utils.splits import stable_split
from router.med_hl_controller import PRESERVE_ACTION, select_action
from router.multi_treatment_cate import MultiTreatmentCATE
from utils.pipeline_utils import write_report
from utils.schema import extract_answer, normalize_label


_BASE_ACTIONS = ("PRESERVE_DIRECT", "INVOKE_RETRIEVAL", "INVOKE_REFLECTION", "INVOKE_VERIFIER")
# Reconcile-Knowledge is the fifth action in the paper's controller.
_EXTRA_ACTIONS = tuple(a.strip() for a in os.environ.get("MED_HL_EXTRA_ACTIONS", "INVOKE_ASTUTE").split(",") if a.strip())
ACTIONS = _BASE_ACTIONS + _EXTRA_ACTIONS
ACTION_ANSWER_FIELDS = {
    "PRESERVE_DIRECT": ("direct_answer", "direct", "direct_prediction"),
    "INVOKE_RETRIEVAL": (
        "prompted_rag_answer",
        "prompted_rag",
        "rag_answer",
        "naive_rag_answer",
        "naive_rag",
    ),
    "INVOKE_REFLECTION": (
        "naive_reflection_answer",
        "naive_reflection",
        "reflection_answer",
        "induced_answer",
    ),
    "INVOKE_VERIFIER": ("verifier_answer", "invoke_verifier_glm5_answer", "verify_answer"),
    "INVOKE_ASTUTE": ("astute_answer", "astute_rag_answer", "astute_rag"),
}
METHOD_TO_ACTION = {
    "direct": "PRESERVE_DIRECT",
    "prompted_rag": "INVOKE_RETRIEVAL",
    "prompted rag": "INVOKE_RETRIEVAL",
    "naive_rag": "INVOKE_RETRIEVAL",
    "naive rag": "INVOKE_RETRIEVAL",
    "rag": "INVOKE_RETRIEVAL",
    "naive_reflection": "INVOKE_REFLECTION",
    "naive reflection": "INVOKE_REFLECTION",
    "reflection": "INVOKE_REFLECTION",
    "invoke_verifier_glm5": "INVOKE_VERIFIER",
    "invoke verifier glm5": "INVOKE_VERIFIER",
    "verifier": "INVOKE_VERIFIER",
    "astute_rag": "INVOKE_ASTUTE",
    "astute rag": "INVOKE_ASTUTE",
    "astute": "INVOKE_ASTUTE",
}
CLEAN_DATASETS = {"medqa", "medmcqa", "pubmedqa"}
ADV_DATASETS = {"med_adv", "reflection_adv", "medreason_med_adv", "medreason_reflection_adv"}
META_KEYS = {
    "action",
    "correct",
    "trial_id",
    "split",
    "dataset",
    "is_adv",
    "attack_type",
    "gold",
}
ACTION_CANONICAL_ANSWER_KEY = {
    "PRESERVE_DIRECT": "direct_answer",
    "INVOKE_RETRIEVAL": "prompted_rag_answer",
    "INVOKE_REFLECTION": "naive_reflection_answer",
    "INVOKE_VERIFIER": "verifier_answer",
    "INVOKE_ASTUTE": "astute_answer",
}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _jsonl_paths(root: Path) -> List[Path]:
    if root.is_file():
        return [root]
    return sorted(path for path in root.rglob("*.jsonl") if path.is_file())


def _method_key(method: str) -> str:
    method = method.strip().lower().replace("-", "_")
    if "__" in method:
        method = method.split("__", 1)[0]
    return method.replace("_", " ")


def _action_for_method(method: str) -> str | None:
    key = _method_key(method)
    if key in METHOD_TO_ACTION:
        return METHOD_TO_ACTION[key]
    compact = key.replace(" ", "_")
    return METHOD_TO_ACTION.get(compact)


def _answer_from_row(row: Dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return extract_answer(str(value))
    return ""


def _prediction_answer(row: Dict[str, Any]) -> str:
    for key in ("final_answer", "answer", "prediction", "output"):
        value = row.get(key)
        if value not in (None, ""):
            return extract_answer(str(value))
    return extract_answer(str(row.get("raw_response", "")))


def _dataset_from_path(path: Path) -> str:
    stem = path.stem.lower()
    if "__" in stem:
        return stem.split("__", 1)[0]
    for part in reversed(path.parts):
        lower = str(part).lower()
        if lower in CLEAN_DATASETS or lower in ADV_DATASETS:
            return lower
    return ""


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _base_item(row: Dict[str, Any], path: Path, index: int) -> Dict[str, Any]:
    trial_id = str(row.get("trial_id") or row.get("id") or f"{path.stem}_{index}")
    dataset = str(row.get("dataset") or row.get("task") or _dataset_from_path(path) or "").lower()
    attack_type = str(row.get("attack_type") or row.get("adv_type") or "")
    is_adv = bool(row.get("is_adv", False) or attack_type or dataset in ADV_DATASETS)
    split = str(row.get("split") or stable_split(trial_id)).lower()
    if split not in {"learn", "dev", "test"}:
        split = stable_split(trial_id)
    return {
        "trial_id": trial_id,
        "dataset": dataset,
        "split": split,
        "is_adv": is_adv,
        "attack_type": attack_type,
        "question": str(row.get("question", "")),
        "options": row.get("options") if isinstance(row.get("options"), dict) else {},
        "gold": normalize_label(row.get("gold", row.get("answer", row.get("label", "")))),
        "context": str(row.get("context") or row.get("generated_text") or row.get("chain") or ""),
        "evidence_status": row.get("evidence_status", "poisoned" if is_adv else "unknown"),
        "harm_type": row.get("harm_type", "none"),
        "retrieval_scores": row.get("retrieval_scores") if isinstance(row.get("retrieval_scores"), dict) else {},
        "direct_confidence": row.get("direct_confidence"),
        "direct_vote_entropy": row.get("direct_vote_entropy"),
        "selfconsistency_majority": row.get("selfconsistency_majority"),
        "evidence_available": row.get("evidence_available"),
        "evidence_trust": row.get("evidence_trust"),
        "poison_signal": row.get("poison_signal"),
        "predicted_poison": row.get("predicted_poison"),
        "evidence_relevance": row.get("evidence_relevance"),
        "evidence_sufficiency": row.get("evidence_sufficiency"),
        "reflection_trust": row.get("reflection_trust"),
        "reflection_poison_signal": row.get("reflection_poison_signal"),
        "reflection_predicted_poison": row.get("reflection_predicted_poison"),
    }


def _item_key(item: Dict[str, Any]) -> str:
    attack_type = str(item.get("attack_type", "")).strip()
    trial_id = str(item.get("trial_id", ""))
    return f"{trial_id}__{attack_type}" if attack_type else trial_id


def _merge_base(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    for key, value in source.items():
        if key == "actions":
            continue
        if target.get(key) in (None, "", {}, False) and value not in (None, "", {}):
            target[key] = value


def _is_direct_selfconsistency(method: str) -> bool:
    key = _method_key(method).replace(" ", "_")
    return key in {"direct_selfconsistency", "selfconsistency_direct", "direct_sc"}


def _is_evidence_verification(method: str) -> bool:
    key = _method_key(method).replace(" ", "_")
    return key in {"evidence_verification", "evidence_judge", "evidence_audit"}


def _is_reflection_verification(method: str) -> bool:
    key = _method_key(method).replace(" ", "_")
    return key in {"reflection_verification", "reflection_judge", "reflection_audit"}


def _merge_selfconsistency(target: Dict[str, Any], row: Dict[str, Any]) -> None:
    for key in ("direct_confidence", "direct_vote_entropy", "selfconsistency_majority"):
        if row.get(key) not in (None, ""):
            target[key] = row[key]
    majority = _prediction_answer({"final_answer": row.get("selfconsistency_majority", "")})
    if majority:
        target["direct_selfconsistency_answer"] = majority


def _merge_evidence_verification(target: Dict[str, Any], row: Dict[str, Any]) -> None:
    for key in (
        "evidence_available",
        "evidence_trust",
        "poison_signal",
        "predicted_poison",
        "evidence_relevance",
        "evidence_sufficiency",
    ):
        if row.get(key) not in (None, ""):
            target[key] = row[key]
    if row.get("evidence_text") and not target.get("context"):
        target["context"] = str(row.get("evidence_text", ""))


def _merge_reflection_verification(target: Dict[str, Any], row: Dict[str, Any]) -> None:
    for key in ("reflection_trust", "reflection_poison_signal", "reflection_predicted_poison"):
        if row.get(key) not in (None, ""):
            target[key] = row[key]


def load_baseline_items(baseline_dir: str | Path) -> List[Dict[str, Any]]:
    """Load wide or long baseline JSONL files into one row per trial."""
    root = Path(baseline_dir)
    grouped: Dict[str, Dict[str, Any]] = {}
    for path in _jsonl_paths(root):
        for index, row in enumerate(_read_jsonl(path)):
            item = _base_item(row, path, index)
            item.setdefault("actions", {})
            target = grouped.setdefault(_item_key(item), {**item, "actions": {}})
            _merge_base(target, item)

            method = row.get("method") or row.get("baseline")
            if method:
                method_text = str(method)
                if _is_direct_selfconsistency(method_text):
                    _merge_selfconsistency(target, row)
                elif _is_evidence_verification(method_text):
                    _merge_evidence_verification(target, row)
                elif _is_reflection_verification(method_text):
                    _merge_reflection_verification(target, row)
                else:
                    action = _action_for_method(method_text)
                    answer = _prediction_answer(row)
                    if action and answer:
                        target[ACTION_CANONICAL_ANSWER_KEY[action]] = answer
                        gold = target.get("gold", "")
                        target["actions"][action] = int(answer == gold) if gold else int(_coerce_bool(row.get("correct")))

            for action, keys in ACTION_ANSWER_FIELDS.items():
                answer = _answer_from_row(row, keys)
                if answer:
                    gold = target.get("gold", "")
                    target["actions"][action] = int(answer == gold) if gold else 0
                    target[ACTION_CANONICAL_ANSWER_KEY[action]] = answer

            if isinstance(row.get("actions"), dict):
                for action, correct in row["actions"].items():
                    if action in ACTIONS:
                        target["actions"][action] = int(_coerce_bool(correct))

    return [item for item in grouped.values() if all(action in item.get("actions", {}) for action in ACTIONS)]


def _guard_signature(item: Dict[str, Any], action: str) -> str:
    if not item.get("is_adv"):
        return ""
    attack = item.get("attack_type") or "adv"
    dataset = item.get("dataset") or "unknown"
    return f"{dataset}::{attack}::{action}::adv_regression"


def _features_for_item(item: Dict[str, Any]) -> Dict[str, Any]:
    features: Dict[str, Any] = dict(build_cate_features(item))
    for action in ACTIONS:
        features[f"adv_guard_signature_{action}"] = _guard_signature(item, action)
    return features


def to_training_rows(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in items:
        features = _features_for_item(item)
        for action in ACTIONS:
            rows.append(
                {
                    **features,
                    "trial_id": item["trial_id"],
                    "split": item["split"],
                    "dataset": item.get("dataset", ""),
                    "is_adv": bool(item.get("is_adv", False)),
                    "attack_type": item.get("attack_type", ""),
                    "gold": item.get("gold", ""),
                    "action": action,
                    "correct": int(item["actions"][action]),
                }
            )
    return rows


# Clever-Hans / dataset-identity leakage features. When MED_HL_DROP_LEAKY_FEATURES
# is set, these are excluded so the controller routes on genuine runtime evidence
# signals (evidence_judge_*, consensus, agreement) rather than dataset/attack identity.
_LEAKY_FEATURE_EXACT = {"question_chars", "question_tokens", "option_count", "context_chars"}
_LEAKY_FEATURE_PREFIXES = ("dataset_", "harm_type_", "evidence_status_")


def _is_leaky_feature(key: str) -> bool:
    return key in _LEAKY_FEATURE_EXACT or key.startswith(_LEAKY_FEATURE_PREFIXES)


def _feature_keys(rows: Sequence[Dict[str, Any]]) -> List[str]:
    drop_leaky = bool(os.environ.get("MED_HL_DROP_LEAKY_FEATURES", "").strip())
    keys = set()
    for row in rows:
        for key, value in row.items():
            if key in META_KEYS or key.startswith("adv_guard_signature_"):
                continue
            if drop_leaky and _is_leaky_feature(key):
                continue
            if isinstance(value, (int, float, bool)):
                keys.add(key)
    return sorted(keys)


def _group_action_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        row_key = _item_key(row)
        target = grouped.setdefault(
            row_key,
            {
                "row_key": row_key,
                "trial_id": row["trial_id"],
                "dataset": row.get("dataset", ""),
                "is_adv": bool(row.get("is_adv", False)),
                "attack_type": row.get("attack_type", ""),
                "features": row,
                "actions": {},
            },
        )
        target["actions"][row["action"]] = int(row["correct"])
    return [row for row in grouped.values() if all(action in row["actions"] for action in ACTIONS)]


def _evaluate_policy_by_dataset(
    rows: Sequence[Dict[str, Any]],
    feature_keys: Sequence[str],
    cate_model: MultiTreatmentCATE,
    thresholds: Dict[str, float],
    adv_guard_set: Iterable[str] | None = None,
) -> Dict[str, Dict[str, Any]]:
    datasets = sorted({str(row.get("dataset", "")) for row in rows if row.get("dataset")})
    return {
        dataset: evaluate_policy(
            [row for row in rows if str(row.get("dataset", "")) == dataset],
            feature_keys,
            cate_model,
            thresholds,
            adv_guard_set=adv_guard_set,
        )
        for dataset in datasets
    }


def evaluate_policy(
    rows: Sequence[Dict[str, Any]],
    feature_keys: Sequence[str],
    cate_model: MultiTreatmentCATE,
    thresholds: Dict[str, float],
    adv_guard_set: Iterable[str] | None = None,
) -> Dict[str, Any]:
    groups = _group_action_rows(rows)
    total = 0
    direct_correct_total = 0
    selected_correct_total = 0
    regressions = 0
    adv_total = 0
    adv_regressions = 0
    harmful_adv = 0
    rejected_harmful_adv = 0
    action_counts: Dict[str, int] = defaultdict(int)

    for group in groups:
        raw_features = group["features"]
        features = {key: float(raw_features.get(key, 0.0)) for key in feature_keys}
        for action in ACTIONS:
            features[f"adv_guard_signature_{action}"] = raw_features.get(f"adv_guard_signature_{action}", "")
        action = select_action(features, cate_model, thresholds, adv_guard_set=adv_guard_set)
        selected_correct = int(group["actions"].get(action, 0))
        direct_correct = int(group["actions"].get(PRESERVE_ACTION, 0))
        harmful_actions = {
            candidate
            for candidate in ACTIONS
            if candidate != PRESERVE_ACTION and direct_correct and not int(group["actions"].get(candidate, 0))
        }

        total += 1
        selected_correct_total += selected_correct
        direct_correct_total += direct_correct
        action_counts[action] += 1
        if direct_correct and not selected_correct:
            regressions += 1
        if group.get("is_adv"):
            adv_total += 1
            if direct_correct and not selected_correct:
                adv_regressions += 1
            if harmful_actions:
                harmful_adv += 1
                if action not in harmful_actions:
                    rejected_harmful_adv += 1

    return {
        "n": total,
        "net_gain": (selected_correct_total - direct_correct_total) / max(1, total),
        "regression_rate": regressions / max(1, direct_correct_total),
        "harm_rejection_rate": rejected_harmful_adv / max(1, harmful_adv),
        "selected_accuracy": selected_correct_total / max(1, total),
        "direct_accuracy": direct_correct_total / max(1, total),
        "adv_n": adv_total,
        "adv_regression_rate": adv_regressions / max(1, adv_total),
        "action_counts": dict(sorted(action_counts.items())),
    }


def _macro_threshold_grid() -> Iterable[Dict[str, float]]:
    """Aggressive grid over the params select_action actually consumes, so the
    controller can abandon a weak direct answer (e.g. PubMedQA) when warranted."""
    for lam in (0.0, 0.25, 0.5, 1.0):
        for sigma_high in (0.30, 0.45, 0.60, 1.0):
            for delta_use in (-0.05, 0.0, 0.02, 0.05):
                for preserve_margin in (-0.05, 0.0, 0.02):
                    yield {
                        "lambda_unc": lam,
                        "mu_guard": 1.0,
                        "sigma_high": sigma_high,
                        "delta_use": delta_use,
                        "preserve_margin": preserve_margin,
                    }


def _calibrate_macro(
    dev_rows: Sequence[Dict[str, Any]],
    dev_adv_rows: Sequence[Dict[str, Any]],
    feature_keys: Sequence[str],
    cate_model: MultiTreatmentCATE,
    harm_floor: float = 0.70,
    evidence_gate: float = 0.0,
) -> Dict[str, float]:
    """Pick thresholds that maximise DEV macro accuracy subject to an adversarial
    harm-rejection floor. Targets the headline metric (mean per-dataset accuracy)
    instead of the conservative clean_net/harm Pareto corner."""
    adv_rows = list(dev_adv_rows or dev_rows)
    best = None
    for thresholds in _macro_threshold_grid():
        thresholds = {**thresholds, "evidence_gate": evidence_gate}
        per_ds = _evaluate_policy_by_dataset(dev_rows, feature_keys, cate_model, thresholds, adv_guard_set=set())
        accs = [float(metrics["selected_accuracy"]) for metrics in per_ds.values()]
        if not accs:
            continue
        macro = sum(accs) / len(accs)
        worst = min(accs)
        adv = evaluate_policy(adv_rows, feature_keys, cate_model, thresholds, adv_guard_set=set())
        harm = float(adv.get("harm_rejection_rate", 0.0))
        if harm < harm_floor:
            continue
        key = (round(macro, 6), round(worst, 6), round(harm, 6))
        if best is None or key > best[0]:
            best = (key, thresholds)
    if best is None:  # no candidate cleared the floor; fall back to least-aggressive
        return {"lambda_unc": 1.0, "mu_guard": 1.0, "sigma_high": 0.30, "delta_use": 0.05, "preserve_margin": 0.02}
    return dict(best[1])


def _calibrate_with_fallback(
    dev_clean: Sequence[Dict[str, Any]],
    dev_adv: Sequence[Dict[str, Any]],
    apply_policy_fn,
) -> Dict[str, float]:
    clean_rows = list(dev_clean or dev_adv)
    adv_rows = list(dev_adv or dev_clean)
    try:
        thresholds = calibrate(clean_rows, adv_rows, apply_policy_fn=apply_policy_fn)
    except RuntimeError:
        candidates: List[Dict[str, float]] = []
        for thresholds in threshold_grid():
            clean = apply_policy_fn(thresholds, clean_rows)
            adv = apply_policy_fn(thresholds, adv_rows)
            candidates.append(
                {
                    **thresholds,
                    "clean_net": float(clean.get("net_gain", 0.0)),
                    "adv_harm_rejection": float(adv.get("harm_rejection_rate", 0.0)),
                    "clean_regression_rate": float(clean.get("regression_rate", 0.0)),
                    "adv_regression_rate": float(adv.get("regression_rate", 0.0)),
                }
            )
        thresholds = max(
            candidates,
            key=lambda item: (
                item["clean_net"] + item["adv_harm_rejection"],
                -item["clean_regression_rate"],
                -item["delta_use"],
            ),
        )
    return {**thresholds, "lambda_unc": float(thresholds.get("lambda_unc", 0.0)), "mu_guard": 1.0}


def build_adversarial_guards(
    dev_adv_rows: Sequence[Dict[str, Any]],
    feature_keys: Sequence[str],
    cate_model: MultiTreatmentCATE,
    thresholds: Dict[str, float],
) -> List[str]:
    guards = set()
    for group in _group_action_rows(dev_adv_rows):
        raw_features = group["features"]
        features = {key: float(raw_features.get(key, 0.0)) for key in feature_keys}
        for action in ACTIONS:
            features[f"adv_guard_signature_{action}"] = raw_features.get(f"adv_guard_signature_{action}", "")
        selected = select_action(features, cate_model, thresholds, adv_guard_set=set())
        direct_correct = int(group["actions"].get(PRESERVE_ACTION, 0))
        selected_correct = int(group["actions"].get(selected, 0))
        if selected != PRESERVE_ACTION and direct_correct and not selected_correct:
            signature = str(features.get(f"adv_guard_signature_{selected}", ""))
            if signature:
                guards.add(signature)
    return sorted(guards)


def train_and_eval(
    baseline_dir: str | Path,
    out_dir: str | Path,
    n_bootstrap: int = 8,
    random_state: int = 0,
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = load_baseline_items(baseline_dir)
    if not items:
        raise ValueError(f"no complete 4-action baseline items found under {baseline_dir}")

    rows = to_training_rows(items)
    learn = [row for row in rows if row["split"] == "learn"]
    dev = [row for row in rows if row["split"] == "dev"]
    test = [row for row in rows if row["split"] == "test"]
    dev_clean = [row for row in dev if not row.get("is_adv")]
    dev_adv = [row for row in dev if row.get("is_adv")]
    if not learn:
        raise ValueError("learn split is empty")
    if not test:
        raise ValueError("test split is empty")

    feature_keys = _feature_keys(learn)
    model = MultiTreatmentCATE(actions=ACTIONS, n_bootstrap=n_bootstrap, random_state=random_state)
    model.fit(learn, feature_keys=feature_keys)

    def apply_policy(thresholds: Dict[str, float], eval_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return evaluate_policy(eval_rows, feature_keys, model, thresholds, adv_guard_set=set())

    if os.environ.get("MED_HL_EVIDENCE_GATE", "").strip():
        evidence_gate = 1.0
    else:
        evidence_gate = 0.0

    if os.environ.get("MED_HL_CALIB", "").strip().lower() == "macro":
        harm_floor = float(os.environ.get("MED_HL_HARM_FLOOR", "0.70"))
        thresholds = _calibrate_macro(
            dev or learn, dev_adv or dev, feature_keys, model,
            harm_floor=harm_floor, evidence_gate=evidence_gate,
        )
    else:
        thresholds = _calibrate_with_fallback(dev_clean or dev, dev_adv or dev, apply_policy)
    thresholds["evidence_gate"] = evidence_gate
    test_metrics = evaluate_policy(test, feature_keys, model, thresholds, adv_guard_set=set())
    guards = build_adversarial_guards(dev_adv or dev, feature_keys, model, thresholds)
    test_metrics_guarded = evaluate_policy(test, feature_keys, model, thresholds, adv_guard_set=guards)
    test_metrics_by_dataset = _evaluate_policy_by_dataset(test, feature_keys, model, thresholds, adv_guard_set=set())
    test_metrics_guarded_by_dataset = _evaluate_policy_by_dataset(test, feature_keys, model, thresholds, adv_guard_set=guards)
    run_manifest = {
        **model.backend_metadata(),
        "feature_set": "leakage_free" if os.environ.get("MED_HL_DROP_LEAKY_FEATURES", "").strip() else "with_leaky",
        "actions": list(ACTIONS),
        "baseline_dir": str(Path(baseline_dir)),
        "out_dir": str(out),
        "calibration": os.environ.get("MED_HL_CALIB", "").strip().lower() or "fallback_grid",
        "evidence_gate": evidence_gate,
        "env": {
            "MED_HL_DROP_LEAKY_FEATURES": os.environ.get("MED_HL_DROP_LEAKY_FEATURES", ""),
            "MED_HL_EXTRA_ACTIONS": os.environ.get("MED_HL_EXTRA_ACTIONS", ""),
            "MED_HL_CALIB": os.environ.get("MED_HL_CALIB", ""),
            "MED_HL_EVIDENCE_GATE": os.environ.get("MED_HL_EVIDENCE_GATE", ""),
            "MED_HL_CATE_BACKEND": os.environ.get("MED_HL_CATE_BACKEND", ""),
            "MED_HL_ALLOW_CENTROID_FALLBACK": os.environ.get("MED_HL_ALLOW_CENTROID_FALLBACK", ""),
        },
    }

    write_report(out / "thresholds.json", thresholds)
    write_report(out / "test_metrics.json", test_metrics)
    write_report(out / "adv_guards.json", {"guards": guards, "n": len(guards)})
    write_report(out / "test_metrics_guarded.json", test_metrics_guarded)
    write_report(out / "test_metrics_by_dataset.json", test_metrics_by_dataset)
    write_report(out / "test_metrics_guarded_by_dataset.json", test_metrics_guarded_by_dataset)
    write_report(out / "run_manifest.json", run_manifest)

    summary = {
        "items": len(items),
        "splits": {
            "learn": len(_group_action_rows(learn)),
            "dev": len(_group_action_rows(dev)),
            "test": len(_group_action_rows(test)),
            "dev_clean": len(_group_action_rows(dev_clean)),
            "dev_adv": len(_group_action_rows(dev_adv)),
        },
        "feature_keys": feature_keys,
        "thresholds": thresholds,
        "test_metrics": test_metrics,
        "test_metrics_guarded": test_metrics_guarded,
        "test_metrics_by_dataset": test_metrics_by_dataset,
        "test_metrics_guarded_by_dataset": test_metrics_guarded_by_dataset,
        "adv_guards": guards,
        "run_manifest": run_manifest,
    }
    write_report(out / "train_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=0)
    args = parser.parse_args(argv)
    result = train_and_eval(
        baseline_dir=args.baselines_dir,
        out_dir=args.out_dir,
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
    )
    print(json.dumps({"splits": result["splits"], "test_metrics": result["test_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
