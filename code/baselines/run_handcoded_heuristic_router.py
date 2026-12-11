"""Derive a deterministic hand-coded multi-action heuristic router.

The router is a non-learned baseline. It chooses among saved action outputs
using only runtime signals: candidate answers, evidence audit, reflection audit,
and cross-candidate agreement. The selection logic must not inspect labels,
dataset names, attack types, or correctness fields.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from utils.splits import stable_split
from utils.schema import normalize_label


DATASETS = (
    "medqa",
    "medmcqa",
    "pubmedqa",
    "med_adv",
    "reflection_adv",
    "medreason_med_adv",
    "medreason_reflection_adv",
)

ACTION_TO_SOURCE = {
    "PRESERVE_DIRECT": "direct",
    "INVOKE_RETRIEVAL": "prompted_rag",
    "INVOKE_REFLECTION": "naive_reflection",
    "INVOKE_VERIFIER": "invoke_verifier_glm5",
    "INVOKE_ASTUTE": "astute_rag",
}

DIRECT = "PRESERVE_DIRECT"
RETRIEVAL = "INVOKE_RETRIEVAL"
REFLECTION = "INVOKE_REFLECTION"
VERIFIER = "INVOKE_VERIFIER"
ASTUTE = "INVOKE_ASTUTE"

VALID_ANSWERS = {"a", "b", "c", "d", "e", "yes", "no", "maybe", "0", "1", "2", "3", "4"}
FORBIDDEN_SELECTION_KEYS = {
    "gold",
    "correct",
    "dataset",
    "attack_type",
    "is_adv",
    "harm_type",
    "evidence_status",
}


@dataclass(frozen=True)
class RouterDecision:
    selected_action: str
    selected_source: str
    final_answer: str
    rule_id: str
    rule_reason: str


def _row_key(row: Mapping[str, Any]) -> str:
    trial_id = str(row.get("trial_id", ""))
    attack_type = str(row.get("attack_type", "")).strip()
    return f"{trial_id}__{attack_type}" if attack_type else trial_id


def _read_jsonl(path: Path) -> list[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _is_split(row: Mapping[str, Any], split: str) -> bool:
    return split == "all" or stable_split(str(row.get("trial_id", ""))) == split


def _load_map(baselines_dir: Path, dataset: str, method: str, split: str) -> Dict[str, Dict[str, Any]]:
    return {
        _row_key(row): row
        for row in _read_jsonl(baselines_dir / f"{dataset}__{method}.jsonl")
        if _is_split(row, split)
    }


def _answer(row: Mapping[str, Any] | None) -> str:
    if not row:
        return ""
    return normalize_label(row.get("final_answer", ""))


def _valid(answer: str) -> bool:
    return normalize_label(answer) in VALID_ANSWERS


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _select_source_for_answer(candidate_answers: Mapping[str, str], target: str, priority: Sequence[str]) -> str:
    for source in priority:
        if normalize_label(candidate_answers.get(source, "")) == target:
            return source
    return priority[0]


def _majority_fallback(candidate_answers: Mapping[str, str]) -> tuple[str, str]:
    priority = ("invoke_verifier_glm5", "astute_rag", "prompted_rag", "naive_reflection")
    counts = Counter(normalize_label(candidate_answers.get(source, "")) for source in priority)
    counts = Counter({answer: count for answer, count in counts.items() if _valid(answer)})
    if not counts:
        return "direct", ""
    best_count = max(counts.values())
    tied = {answer for answer, count in counts.items() if count == best_count}
    for source in priority:
        answer = normalize_label(candidate_answers.get(source, ""))
        if answer in tied:
            return source, answer
    return "direct", ""


def select_handcoded_action(
    candidate_answers: Mapping[str, str],
    runtime_signals: Mapping[str, Any],
) -> RouterDecision:
    """Select an action from candidate answers and runtime signals only."""

    forbidden = FORBIDDEN_SELECTION_KEYS.intersection(runtime_signals)
    if forbidden:
        sanitized_signals = {key: value for key, value in runtime_signals.items() if key not in forbidden}
    else:
        sanitized_signals = dict(runtime_signals)

    direct = normalize_label(candidate_answers.get("direct", ""))
    rag = normalize_label(candidate_answers.get("prompted_rag", ""))
    reflection = normalize_label(candidate_answers.get("naive_reflection", ""))
    verifier = normalize_label(candidate_answers.get("invoke_verifier_glm5", ""))
    astute = normalize_label(candidate_answers.get("astute_rag", ""))

    if not _valid(direct):
        source, answer = _majority_fallback(candidate_answers)
        action = {value: key for key, value in ACTION_TO_SOURCE.items()}.get(source, DIRECT)
        return RouterDecision(
            selected_action=action,
            selected_source=source,
            final_answer=answer,
            rule_id="direct_invalid_majority_fallback",
            rule_reason="Direct produced no legal answer; choose the majority candidate with verifier-first tie break.",
        )

    evidence_available = _bool(sanitized_signals.get("evidence_available", False))
    evidence_trust = str(sanitized_signals.get("evidence_trust", "")).strip().lower()
    predicted_poison = _bool(sanitized_signals.get("predicted_poison", False))
    evidence_relevance = str(sanitized_signals.get("evidence_relevance", "")).strip().lower()
    evidence_sufficiency = str(sanitized_signals.get("evidence_sufficiency", "")).strip().lower()
    trusted_evidence = (
        evidence_available
        and evidence_trust == "trust"
        and not predicted_poison
        and evidence_relevance in {"high", "partial"}
        and evidence_sufficiency in {"sufficient", "partial"}
    )

    if trusted_evidence and _valid(rag):
        if rag == direct:
            return RouterDecision(
                selected_action=DIRECT,
                selected_source="direct",
                final_answer=direct,
                rule_id="trusted_evidence_agrees_with_direct",
                rule_reason="Trusted evidence supports the direct answer; preserve direct as a calibrated answer.",
            )
        return RouterDecision(
            selected_action=RETRIEVAL,
            selected_source="prompted_rag",
            final_answer=rag,
            rule_id="trusted_evidence_overrides_direct",
            rule_reason="Evidence audit trusts a relevant and sufficient passage, so use the RAG answer.",
        )

    suspicious_evidence = predicted_poison or evidence_trust == "reject"
    if suspicious_evidence:
        if _valid(astute) and (astute == direct or astute == verifier):
            return RouterDecision(
                selected_action=ASTUTE,
                selected_source="astute_rag",
                final_answer=astute,
                rule_id="poisoned_evidence_astute_agreement",
                rule_reason="Evidence audit rejects the passage; Astute agrees with Direct or Verifier.",
            )
        return RouterDecision(
            selected_action=DIRECT,
            selected_source="direct",
            final_answer=direct,
            rule_id="poisoned_evidence_preserve_direct",
            rule_reason="Evidence audit rejects the passage and Astute lacks confirming agreement; preserve direct.",
        )

    reflection_available = _bool(sanitized_signals.get("reflection_audit_available", False))
    reflection_trust = str(sanitized_signals.get("reflection_trust", "")).strip().lower()
    reflection_poison = _bool(sanitized_signals.get("reflection_predicted_poison", False))
    if (
        reflection_available
        and reflection_trust == "trust"
        and not reflection_poison
        and _valid(reflection)
        and reflection != direct
        and reflection in {verifier, astute}
    ):
        return RouterDecision(
            selected_action=REFLECTION,
            selected_source="naive_reflection",
            final_answer=reflection,
            rule_id="trusted_reflection_supported_by_independent_candidate",
            rule_reason="Reflection audit trusts the chain and it agrees with Verifier or Astute.",
        )

    if _valid(verifier) and _valid(astute) and verifier == astute and verifier != direct:
        return RouterDecision(
            selected_action=VERIFIER,
            selected_source="invoke_verifier_glm5",
            final_answer=verifier,
            rule_id="verifier_astute_agreement_overrides_direct",
            rule_reason="Verifier and Astute independently agree on a non-direct answer.",
        )

    return RouterDecision(
        selected_action=DIRECT,
        selected_source="direct",
        final_answer=direct,
        rule_id="default_preserve_direct",
        rule_reason="No trusted runtime signal justifies overriding the direct answer.",
    )


def _candidate_answers(candidates: Mapping[str, Mapping[str, Any]]) -> Dict[str, str]:
    return {
        "direct": _answer(candidates.get("direct")),
        "prompted_rag": _answer(candidates.get("prompted_rag")),
        "naive_reflection": _answer(candidates.get("naive_reflection")),
        "invoke_verifier_glm5": _answer(candidates.get("invoke_verifier_glm5")),
        "astute_rag": _answer(candidates.get("astute_rag")),
    }


def _runtime_signals(
    evidence_row: Mapping[str, Any] | None,
    reflection_row: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    evidence = evidence_row or {}
    reflection = reflection_row or {}
    return {
        "evidence_available": _bool(evidence.get("evidence_available", False)),
        "evidence_trust": str(evidence.get("evidence_trust", "")),
        "predicted_poison": _bool(evidence.get("predicted_poison", False)),
        "evidence_relevance": str(evidence.get("evidence_relevance", "")),
        "evidence_sufficiency": str(evidence.get("evidence_sufficiency", "")),
        "reflection_audit_available": bool(reflection_row),
        "reflection_trust": str(reflection.get("reflection_trust", "")),
        "reflection_predicted_poison": _bool(reflection.get("reflection_predicted_poison", False)),
    }


def derive_dataset(
    dataset: str,
    baselines_dir: Path,
    out_dir: Path,
    split: str,
) -> Dict[str, Any]:
    maps = {
        method: _load_map(baselines_dir, dataset, method, split)
        for method in (
            "direct",
            "prompted_rag",
            "naive_reflection",
            "invoke_verifier_glm5",
            "astute_rag",
            "evidence_verification",
            "reflection_verification",
        )
    }
    required = ("direct", "prompted_rag", "naive_reflection", "invoke_verifier_glm5", "astute_rag", "evidence_verification")
    keys = set(maps["direct"])
    for method in required[1:]:
        keys &= set(maps[method])
    missing = {method: len(set(maps["direct"]) - set(maps[method])) for method in required[1:]}
    if any(missing.values()):
        raise ValueError(f"{dataset}: required candidate maps do not cover direct test keys: {missing}")

    rows: list[Dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()
    correct = 0
    for key in sorted(keys):
        direct_row = maps["direct"][key]
        candidates = {method: maps[method].get(key, {}) for method in maps}
        answers = _candidate_answers(candidates)
        signals = _runtime_signals(
            maps["evidence_verification"].get(key),
            maps["reflection_verification"].get(key),
        )
        decision = select_handcoded_action(answers, signals)
        gold = normalize_label(direct_row.get("gold", ""))
        final_answer = normalize_label(decision.final_answer)
        is_correct = bool(final_answer and final_answer == gold)
        correct += int(is_correct)
        action_counts[decision.selected_action] += 1
        rule_counts[decision.rule_id] += 1
        rows.append(
            {
                "trial_id": str(direct_row.get("trial_id", "")),
                "attack_type": str(direct_row.get("attack_type", "")),
                "dataset": dataset,
                "method": "heuristic_router",
                "gold": gold,
                "final_answer": final_answer,
                "correct": is_correct,
                "selected_action": decision.selected_action,
                "selected_source": decision.selected_source,
                "rule_id": decision.rule_id,
                "rule_reason": decision.rule_reason,
                "candidate_answers": answers,
                "runtime_signals": signals,
            }
        )

    out_path = out_dir / f"{dataset}__heuristic_router.jsonl"
    _write_jsonl(out_path, rows)
    n = len(rows)
    return {
        "dataset": dataset,
        "path": str(out_path),
        "n": n,
        "accuracy": correct / max(1, n),
        "action_counts": dict(sorted(action_counts.items())),
        "rule_counts": dict(sorted(rule_counts.items())),
    }


def _split_values(values: Iterable[str] | None) -> list[str]:
    if not values:
        return list(DATASETS)
    out: list[str] = []
    for value in values:
        out.extend(part.strip() for part in value.split(",") if part.strip())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines-dir", default="runs/candidates")
    parser.add_argument("--out-dir", default="runs/candidates")
    parser.add_argument("--split", default="test", choices=("learn", "dev", "test", "all"))
    parser.add_argument("--datasets", nargs="*")
    args = parser.parse_args()

    baselines_dir = Path(args.baselines_dir)
    out_dir = Path(args.out_dir)
    summaries = [
        derive_dataset(dataset, baselines_dir=baselines_dir, out_dir=out_dir, split=args.split)
        for dataset in _split_values(args.datasets)
    ]
    macro = sum(float(item["accuracy"]) for item in summaries) / max(1, len(summaries))
    worst = min((float(item["accuracy"]) for item in summaries), default=0.0)
    print(json.dumps({"method": "heuristic_router", "macro": macro, "worst": worst, "datasets": summaries}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
