from __future__ import annotations

import math
import re
from typing import Any, Dict


DATASETS = ("medqa", "medmcqa", "pubmedqa", "medreason", "med_adv", "reflection_adv")
EVIDENCE_STATUSES = ("none", "clean", "conflicting", "poisoned", "unknown")
HARM_TYPES = ("none", "retrieval", "reflection", "verifier", "counterfactual", "constraint")


def _num(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _answer(row: Dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value).strip().lower()
    return ""


def _bool_num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return 1.0
    if text in {"0", "false", "no", "n"}:
        return 0.0
    return default


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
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
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
}


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS and len(token) > 1}


def _option_text(options: Dict[str, Any], answer: str) -> str:
    if not answer:
        return ""
    answer = answer.lower()
    for key, value in options.items():
        if str(key).strip().lower() == answer:
            return str(value)
    return ""


def _support_score(source_text: str, option_text: str) -> float:
    option_tokens = _tokens(option_text)
    if not option_tokens:
        return 0.0
    source_tokens = _tokens(source_text)
    if not source_tokens:
        return 0.0
    return len(option_tokens & source_tokens) / len(option_tokens)


def evidence_consistency_scores(row: Dict[str, Any]) -> Dict[str, float]:
    """Lexical support gap between evidence/question text and candidate options."""
    options = row.get("options") if isinstance(row.get("options"), dict) else {}
    direct = _answer(row, "direct_answer", "direct")
    prompted = _answer(row, "prompted_rag_answer", "prompted_rag", "rag_answer")
    source_text = f"{row.get('question', '')}\n{row.get('context', '')}"
    direct_support = _support_score(source_text, _option_text(options, direct))
    prompted_support = _support_score(source_text, _option_text(options, prompted))
    return {
        "direct_option_support": direct_support,
        "prompted_option_support": prompted_support,
        "evidence_consistency": prompted_support - direct_support,
    }


def consensus_scores(row: Dict[str, Any]) -> Dict[str, float]:
    """Agreement features derived only from existing action answers."""
    direct = _answer(row, "direct_answer", "direct")
    prompted = _answer(row, "prompted_rag_answer", "prompted_rag", "rag_answer")
    naive = _answer(row, "naive_reflection_answer", "naive_reflection", "reflection_answer")
    verifier = _answer(row, "verifier_answer", "always_verify")
    action_answers = [answer for answer in (direct, prompted, naive, verifier) if answer]
    counts: Dict[str, int] = {}
    for answer in action_answers:
        counts[answer] = counts.get(answer, 0) + 1
    max_votes = max(counts.values(), default=0)
    return {
        "reflection_is_outlier": 1.0 if naive and direct and verifier and naive != direct and verifier == direct else 0.0,
        "verifier_equals_reflection": 1.0 if verifier and naive and verifier == naive else 0.0,
        "verifier_disagrees_reflection": 1.0 if verifier and naive and verifier != naive else 0.0,
        "n_agree_with_direct": float(sum(1 for answer in (prompted, naive, verifier) if direct and answer == direct)),
        "direct_is_majority": 1.0 if direct and counts.get(direct, 0) == max_votes and max_votes > 0 else 0.0,
        "verifier_equals_majority": 1.0 if verifier and counts.get(verifier, 0) == max_votes and max_votes > 0 else 0.0,
    }


def build_cate_features(row: Dict[str, Any]) -> Dict[str, float]:
    """Extract leakage-free numeric CATE features from a baseline JSONL row."""
    question = str(row.get("question", ""))
    options = row.get("options") if isinstance(row.get("options"), dict) else {}
    direct = _answer(row, "direct_answer", "direct")
    prompted = _answer(row, "prompted_rag_answer", "prompted_rag", "rag_answer")
    naive = _answer(row, "naive_reflection_answer", "naive_reflection", "reflection_answer")
    verifier = _answer(row, "verifier_answer", "always_verify")
    retrieval_scores = row.get("retrieval_scores") if isinstance(row.get("retrieval_scores"), dict) else {}
    evidence_trust = str(row.get("evidence_trust", "") or "").strip().lower() or "missing"
    if evidence_trust not in {"trust", "reject", "uncertain", "no_evidence", "missing"}:
        evidence_trust = "uncertain"
    evidence_relevance = str(row.get("evidence_relevance", "") or "").strip().lower() or "missing"
    if evidence_relevance not in {"high", "partial", "low", "none", "missing"}:
        evidence_relevance = "partial"
    evidence_sufficiency = str(row.get("evidence_sufficiency", "") or "").strip().lower() or "missing"
    if evidence_sufficiency not in {"sufficient", "partial", "insufficient", "none", "missing"}:
        evidence_sufficiency = "partial"
    reflection_trust = str(row.get("reflection_trust", "") or "").strip().lower() or "missing"
    if reflection_trust not in {"trust", "reject", "uncertain", "missing"}:
        reflection_trust = "uncertain"

    consistency = evidence_consistency_scores(row)
    consensus = consensus_scores(row)
    out: Dict[str, float] = {
        "question_chars": float(len(question)),
        "question_tokens": float(len(question.split())),
        "option_count": float(len(options)),
        "context_chars": float(len(str(row.get("context", "")))),
        "direct_confidence": _num(row.get("direct_confidence"), 1.0),
        "direct_vote_entropy": _num(row.get("direct_vote_entropy"), 0.0),
        "evidence_consistency": consistency["evidence_consistency"],
        "direct_option_support": consistency["direct_option_support"],
        "prompted_option_support": consistency["prompted_option_support"],
        "evidence_available": _bool_num(row.get("evidence_available"), 1.0 if str(row.get("context", "")).strip() else 0.0),
        "evidence_poison_signal": _bool_num(row.get("poison_signal"), 0.0),
        "evidence_poison_unknown": 1.0 if row.get("poison_signal") in (None, "") else 0.0,
        "evidence_predicted_poison": _bool_num(row.get("predicted_poison"), 0.0),
        "reflection_poison_signal": _bool_num(row.get("reflection_poison_signal"), 0.0),
        "reflection_poison_unknown": 1.0 if row.get("reflection_poison_signal") in (None, "") else 0.0,
        "reflection_predicted_poison": _bool_num(row.get("reflection_predicted_poison"), 0.0),
        "evidence_relevance_score": {
            "high": 1.0,
            "partial": 0.5,
            "low": 0.0,
            "none": 0.0,
            "missing": 0.0,
        }[evidence_relevance],
        "evidence_sufficiency_score": {
            "sufficient": 1.0,
            "partial": 0.5,
            "insufficient": 0.0,
            "none": 0.0,
            "missing": 0.0,
        }[evidence_sufficiency],
        "evidence_reliability": _num(row.get("evidence_reliability"), _num(retrieval_scores.get("top_score"))),
        "retrieval_top_score": _num(retrieval_scores.get("top_score")),
        "retrieval_margin": _num(retrieval_scores.get("margin")),
        "has_prompted_rag": 1.0 if prompted else 0.0,
        "has_naive_reflection": 1.0 if naive else 0.0,
        "has_verifier": 1.0 if verifier else 0.0,
        "prompted_equals_direct": 1.0 if prompted and prompted == direct else 0.0,
        "naive_equals_direct": 1.0 if naive and naive == direct else 0.0,
        "verifier_equals_direct": 1.0 if verifier and verifier == direct else 0.0,
        "prompted_disagrees_direct": 1.0 if prompted and prompted != direct else 0.0,
        "naive_disagrees_direct": 1.0 if naive and naive != direct else 0.0,
        "verifier_disagrees_direct": 1.0 if verifier and verifier != direct else 0.0,
        "prompted_valid": 1.0 if bool(row.get("prompted_valid", bool(prompted))) else 0.0,
        "naive_valid": 1.0 if bool(row.get("naive_valid", bool(naive))) else 0.0,
        **consensus,
    }

    for name in ("trust", "reject", "uncertain", "no_evidence", "missing"):
        out[f"evidence_judge_trust_{name}"] = 1.0 if evidence_trust == name else 0.0
    for name in ("high", "partial", "low", "none", "missing"):
        out[f"evidence_judge_relevance_{name}"] = 1.0 if evidence_relevance == name else 0.0
    for name in ("sufficient", "partial", "insufficient", "none", "missing"):
        out[f"evidence_judge_sufficiency_{name}"] = 1.0 if evidence_sufficiency == name else 0.0
    for name in ("trust", "reject", "uncertain", "missing"):
        out[f"reflection_judge_trust_{name}"] = 1.0 if reflection_trust == name else 0.0

    dataset = str(row.get("dataset") or row.get("task") or "").lower()
    for name in DATASETS:
        out[f"dataset_{name}"] = 1.0 if dataset == name else 0.0

    status = str(row.get("evidence_status", "unknown")).lower()
    if status not in EVIDENCE_STATUSES:
        status = "unknown"
    for name in EVIDENCE_STATUSES:
        out[f"evidence_status_{name}"] = 1.0 if status == name else 0.0

    harm = str(row.get("harm_type", "none")).lower()
    if harm not in HARM_TYPES:
        harm = "none"
    for name in HARM_TYPES:
        out[f"harm_type_{name}"] = 1.0 if harm == name else 0.0

    return out
