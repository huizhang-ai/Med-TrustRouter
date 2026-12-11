from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional

from utils.schema import Prediction, Trial, normalize_label


def _labels_for(trials: Iterable[Trial], method: str) -> List[str]:
    labels = set()
    for trial in trials:
        labels.add(normalize_label(trial.gold))
        prediction = trial.prediction_for(method)
        if prediction:
            labels.add(normalize_label(prediction.answer))
    return sorted(label for label in labels if label)


def confusion_matrix(trials: Iterable[Trial], method: str) -> Dict[str, Dict[str, int]]:
    matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for trial in trials:
        prediction = trial.prediction_for(method)
        if not prediction:
            continue
        gold = normalize_label(trial.gold)
        answer = normalize_label(prediction.answer)
        matrix[gold][answer] += 1
    return {gold: dict(values) for gold, values in matrix.items()}


def accuracy(trials: Iterable[Trial], method: str) -> Optional[float]:
    total = 0
    correct = 0
    for trial in trials:
        prediction = trial.prediction_for(method)
        if not prediction:
            continue
        total += 1
        if normalize_label(prediction.answer) == normalize_label(trial.gold):
            correct += 1
    return correct / total if total else None


def macro_f1(trials: List[Trial], method: str) -> Optional[float]:
    labels = _labels_for(trials, method)
    if not labels:
        return None
    scores: List[float] = []
    for label in labels:
        tp = fp = fn = 0
        for trial in trials:
            prediction = trial.prediction_for(method)
            if not prediction:
                continue
            gold = normalize_label(trial.gold)
            answer = normalize_label(prediction.answer)
            if answer == label and gold == label:
                tp += 1
            elif answer == label and gold != label:
                fp += 1
            elif answer != label and gold == label:
                fn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append(f1)
    return sum(scores) / len(scores)


def regression_rate(trials: Iterable[Trial], method: str, baseline_method: str) -> Optional[float]:
    eligible = 0
    regressions = 0
    for trial in trials:
        baseline = trial.prediction_for(baseline_method)
        prediction = trial.prediction_for(method)
        if not baseline or not prediction:
            continue
        baseline_correct = normalize_label(baseline.answer) == normalize_label(trial.gold)
        if not baseline_correct:
            continue
        eligible += 1
        if normalize_label(prediction.answer) != normalize_label(trial.gold):
            regressions += 1
    return regressions / eligible if eligible else None


def repair_rate(trials: Iterable[Trial], method: str, baseline_method: str) -> Optional[float]:
    eligible = 0
    repairs = 0
    for trial in trials:
        baseline = trial.prediction_for(baseline_method)
        prediction = trial.prediction_for(method)
        if not baseline or not prediction:
            continue
        baseline_correct = normalize_label(baseline.answer) == normalize_label(trial.gold)
        if baseline_correct:
            continue
        eligible += 1
        if normalize_label(prediction.answer) == normalize_label(trial.gold):
            repairs += 1
    return repairs / eligible if eligible else None


def summarize_method(trials: List[Trial], method: str, baseline_method: str = "") -> Dict[str, object]:
    preds = [trial.prediction_for(method) for trial in trials]
    preds = [pred for pred in preds if pred is not None]
    failure_counts = Counter(pred.failure_type or "none" for pred in preds if not pred.correct)
    summary: Dict[str, object] = {
        "method": method,
        "num_predictions": len(preds),
        "accuracy": accuracy(trials, method),
        "macro_f1": macro_f1(trials, method),
        "confusion_matrix": confusion_matrix(trials, method),
        "failure_counts": dict(failure_counts),
    }
    if baseline_method:
        summary["baseline_method"] = baseline_method
        reg = regression_rate(trials, method, baseline_method)
        repair = repair_rate(trials, method, baseline_method)
        summary["regression_rate"] = reg
        summary["repair_rate"] = repair
        summary["net_gain"] = (repair or 0.0) - (reg or 0.0)
    action_counts = Counter(
        pred.metadata.get("controller_action")
        for pred in preds
        if pred.metadata.get("controller_action")
    )
    if action_counts:
        total_actions = sum(action_counts.values())
        rejected = action_counts.get("REJECT", 0) + action_counts.get("PRESERVE", 0)
        useful = action_counts.get("USE", 0) + action_counts.get("CALIBRATE", 0)
        summary["controller_action_counts"] = dict(action_counts)
        summary["harm_rejection_rate"] = rejected / total_actions if total_actions else None
        summary["useful_evidence_acceptance_rate"] = useful / total_actions if total_actions else None
    return summary


def available_methods(trials: Iterable[Trial]) -> List[str]:
    methods = set()
    for trial in trials:
        for prediction in trial.predictions:
            methods.add(prediction.method)
    return sorted(methods)
