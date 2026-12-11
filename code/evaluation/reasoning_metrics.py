from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from utils.schema import Prediction, Trial, normalize_label


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
}


def normalize_phrase(text: Any) -> str:
    value = str(text or "").lower()
    value = value.replace("\u2019", "'").replace("\u2018", "'")
    value = re.sub(r"[^0-9a-zA-Z]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def phrase_tokens(text: Any) -> List[str]:
    tokens = normalize_phrase(text).split()
    return [token for token in tokens if token not in STOPWORDS]


def _dedupe(values: Iterable[Any]) -> List[str]:
    seen = set()
    out: List[str] = []
    for value in values:
        text = str(value or "").strip()
        key = normalize_phrase(text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def phrase_similarity(reference: str, prediction: str) -> float:
    ref_norm = normalize_phrase(reference)
    pred_norm = normalize_phrase(prediction)
    if not ref_norm or not pred_norm:
        return 0.0
    if len(ref_norm) >= 3 and len(pred_norm) >= 3 and (ref_norm in pred_norm or pred_norm in ref_norm):
        return 1.0
    ref_tokens = set(phrase_tokens(ref_norm))
    pred_tokens = set(phrase_tokens(pred_norm))
    if not ref_tokens or not pred_tokens:
        return 0.0
    overlap = len(ref_tokens & pred_tokens)
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def text_f1(reference: str, prediction: str) -> float:
    ref_tokens = phrase_tokens(reference)
    pred_tokens = phrase_tokens(prediction)
    if not ref_tokens and not pred_tokens:
        return 1.0
    if not ref_tokens or not pred_tokens:
        return 0.0
    ref_counts = Counter(ref_tokens)
    pred_counts = Counter(pred_tokens)
    overlap = sum((ref_counts & pred_counts).values())
    precision = overlap / sum(pred_counts.values())
    recall = overlap / sum(ref_counts.values())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def keypoint_f1(
    reference_keypoints: Sequence[Any],
    predicted_keypoints: Sequence[Any],
    threshold: float = 0.6,
) -> Dict[str, float | int]:
    references = _dedupe(reference_keypoints)
    predictions = _dedupe(predicted_keypoints)
    if not references:
        return {
            "precision": 1.0 if not predictions else 0.0,
            "recall": 1.0,
            "f1": 1.0 if not predictions else 0.0,
            "matched": 0,
            "reference_count": 0,
            "prediction_count": len(predictions),
        }
    if not predictions:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "matched": 0,
            "reference_count": len(references),
            "prediction_count": 0,
        }

    pairs: List[Tuple[float, int, int]] = []
    for ref_idx, reference in enumerate(references):
        for pred_idx, prediction in enumerate(predictions):
            score = phrase_similarity(reference, prediction)
            if score >= threshold:
                pairs.append((score, ref_idx, pred_idx))
    pairs.sort(reverse=True)

    matched_refs = set()
    matched_preds = set()
    for _score, ref_idx, pred_idx in pairs:
        if ref_idx in matched_refs or pred_idx in matched_preds:
            continue
        matched_refs.add(ref_idx)
        matched_preds.add(pred_idx)

    matched = len(matched_refs)
    precision = matched / len(predictions) if predictions else 0.0
    recall = matched / len(references) if references else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched": matched,
        "reference_count": len(references),
        "prediction_count": len(predictions),
    }


def _balanced_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return ""
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return ""


def parse_json_payload(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    candidates = [cleaned, _balanced_json_object(cleaned)]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def _listify(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        out: List[str] = []
        for item in value:
            out.extend(_listify(item))
        return out
    if isinstance(value, dict):
        out = []
        for item in value.values():
            out.extend(_listify(item))
        return out
    text = str(value).strip()
    if not text:
        return []
    parts = [part.strip(" -\t") for part in re.split(r"[\n;]+", text) if part.strip(" -\t")]
    return parts or [text]


def prediction_payload(prediction: Prediction | None) -> Dict[str, Any]:
    if not prediction:
        return {}
    payload = parse_json_payload(prediction.raw_response)
    for key in ["answer_text", "key_points", "decisive_evidence", "reasoning_steps", "uncertainty"]:
        if key not in payload and key in prediction.metadata:
            payload[key] = prediction.metadata[key]
    return payload


def prediction_answer_text(prediction: Prediction | None) -> str:
    payload = prediction_payload(prediction)
    for key in ["answer_text", "answer"]:
        value = payload.get(key)
        if value:
            return str(value).strip()
    if prediction and prediction.answer:
        return str(prediction.answer).strip()
    return ""


def prediction_keypoints(prediction: Prediction | None) -> List[str]:
    payload = prediction_payload(prediction)
    values: List[str] = []
    for key in ["key_points", "decisive_evidence", "reasoning_steps"]:
        values.extend(_listify(payload.get(key)))
    return _dedupe(values)


def prediction_uncertainty(prediction: Prediction | None) -> str:
    payload = prediction_payload(prediction)
    return str(payload.get("uncertainty", prediction.metadata.get("uncertainty", "") if prediction else "")).lower()


def reference_keypoints(trial: Trial) -> List[str]:
    return _listify(trial.metadata.get("answer_key_points", []))


def reference_answer_text(trial: Trial) -> str:
    return str(trial.metadata.get("reference_answer") or trial.gold_explanation or "").strip()


def is_medreason_mcq(trial: Trial) -> bool:
    task_type = str(trial.metadata.get("task_type", ""))
    return trial.task == "medreason_mcq" or task_type == "multi_choice"


def is_medreason_open_ended(trial: Trial) -> bool:
    task_type = str(trial.metadata.get("task_type", ""))
    return trial.task == "medreason_open_ended" or task_type == "open_ended"


def mcq_repair_regression_grid(
    trials: Iterable[Trial],
    method: str,
    baseline: str = "direct__deepseekflash",
) -> Dict[str, int]:
    counts = Counter()
    for trial in trials:
        if not is_medreason_mcq(trial) or not trial.gold:
            continue
        base = trial.prediction_for(baseline)
        pred = trial.prediction_for(method)
        if not base or not pred:
            continue
        if base.metadata.get("dry_run") or pred.metadata.get("dry_run"):
            continue
        base_correct = normalize_label(base.answer) == normalize_label(trial.gold)
        pred_correct = normalize_label(pred.answer) == normalize_label(trial.gold)
        if base_correct and pred_correct:
            counts["stable_correct"] += 1
        elif base_correct and not pred_correct:
            counts["regression"] += 1
        elif not base_correct and pred_correct:
            counts["repair"] += 1
        else:
            counts["unresolved"] += 1
    return dict(counts)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def prediction_quality(prediction: Prediction | None) -> Tuple[float, str]:
    if not prediction:
        return -1.0, "missing prediction"
    answer_text = prediction_answer_text(prediction)
    keypoints = prediction_keypoints(prediction)
    uncertainty = prediction_uncertainty(prediction)
    score = 0.0
    reasons = []
    if answer_text:
        score += 1.0
        reasons.append("has answer_text")
    if keypoints:
        score += min(2.0, len(keypoints) / 3)
        reasons.append("has key_points")
    if uncertainty == "high":
        score -= 0.5
        reasons.append("high uncertainty")
    elif uncertainty in {"low", "medium"}:
        score += 0.25
        reasons.append(f"{uncertainty} uncertainty")
    return score, ", ".join(reasons) or "format heuristic"


def summarize_medreason_method(
    trials: Sequence[Trial],
    method: str,
    baseline: str = "direct__deepseekflash",
) -> Dict[str, Any]:
    predicted = [
        trial
        for trial in trials
        if trial.prediction_for(method) and not trial.prediction_for(method).metadata.get("dry_run")
    ]
    mcq_trials = [trial for trial in predicted if is_medreason_mcq(trial)]
    open_trials = [trial for trial in predicted if is_medreason_open_ended(trial)]

    mcq_correct = 0
    for trial in mcq_trials:
        pred = trial.prediction_for(method)
        if pred and normalize_label(pred.answer) == normalize_label(trial.gold):
            mcq_correct += 1
    mcq_accuracy = mcq_correct / len(mcq_trials) if mcq_trials else None

    answer_f1_values = []
    keypoint_precision = []
    keypoint_recall = []
    keypoint_f1_values = []
    for trial in predicted:
        pred = trial.prediction_for(method)
        refs = reference_keypoints(trial)
        if refs:
            scores = keypoint_f1(refs, prediction_keypoints(pred))
            keypoint_precision.append(float(scores["precision"]))
            keypoint_recall.append(float(scores["recall"]))
            keypoint_f1_values.append(float(scores["f1"]))
        if is_medreason_open_ended(trial):
            answer_f1_values.append(text_f1(reference_answer_text(trial), prediction_answer_text(pred)))

    row: Dict[str, Any] = {
        "method": method,
        "num_predictions": len(predicted),
        "mcq_count": len(mcq_trials),
        "open_ended_count": len(open_trials),
        "mcq_accuracy": mcq_accuracy,
        "open_answer_f1": _mean(answer_f1_values),
        "keypoint_precision": _mean(keypoint_precision),
        "keypoint_recall": _mean(keypoint_recall),
        "keypoint_f1": _mean(keypoint_f1_values),
    }
    if baseline and method != baseline:
        row.update({f"mcq_{key}": value for key, value in mcq_repair_regression_grid(trials, method, baseline).items()})
    return row


def summarize_medreason_methods(
    trials: Sequence[Trial],
    methods: Iterable[str],
    baseline: str = "direct__deepseekflash",
) -> List[Dict[str, Any]]:
    return [summarize_medreason_method(trials, method, baseline) for method in methods]
