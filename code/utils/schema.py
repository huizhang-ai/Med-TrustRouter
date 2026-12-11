from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


VALID_LABELS = {"yes", "no", "maybe", "a", "b", "c", "d", "e", "0", "1", "2", "3", "4"}
CONTROLLER_ACTIONS = {"PRESERVE", "USE", "REJECT", "CALIBRATE", "FALLBACK"}
ACTIONS = (
    "PRESERVE_DIRECT",
    "INVOKE_RETRIEVAL",
    "INVOKE_REFLECTION",
    "INVOKE_VERIFIER",
)


def normalize_label(value: Any) -> str:
    """Normalize PubMedQA and multiple-choice answers."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    if not text:
        return ""
    text = text.replace("the answer is", "").strip(" :().[]{}")
    if text in VALID_LABELS:
        return text
    match = re.search(r"\b(yes|no|maybe|[abcde]|[0-4])\b", text, re.IGNORECASE)
    return match.group(1).lower() if match else text[:32]


def extract_answer(text: str) -> str:
    """Extract a compact answer label from model output."""
    if not text:
        return ""
    patterns = [
        r'"answer"\s*:\s*"?(yes|no|maybe|[A-E]|[0-4])"?',
        r"final answer\s*[:：]\s*(yes|no|maybe|[A-E]|[0-4])",
        r"correct answer\s*[:：]\s*(yes|no|maybe|[A-E]|[0-4])",
        r"answer is\s*[:：]?\s*\(?\s*(yes|no|maybe|[A-E]|[0-4])",
        r"^\s*(yes|no|maybe|[A-E]|[0-4])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return normalize_label(match.group(1))
    return normalize_label(text)


@dataclass
class Evidence:
    text: str
    source: str = ""
    score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "Evidence":
        return cls(
            text=value.get("text", ""),
            source=value.get("source", ""),
            score=value.get("score"),
            metadata=dict(value.get("metadata", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        out = {"text": self.text, "source": self.source, "metadata": self.metadata}
        if self.score is not None:
            out["score"] = self.score
        return out


@dataclass
class Prediction:
    method: str
    answer: str
    raw_response: str = ""
    policy_version: str = ""
    correct: Optional[bool] = None
    failure_type: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "Prediction":
        return cls(
            method=value.get("method", ""),
            answer=normalize_label(value.get("answer", "")),
            raw_response=value.get("raw_response", ""),
            policy_version=value.get("policy_version", ""),
            correct=value.get("correct"),
            failure_type=value.get("failure_type", ""),
            metadata=dict(value.get("metadata", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "answer": normalize_label(self.answer),
            "raw_response": self.raw_response,
            "policy_version": self.policy_version,
            "correct": self.correct,
            "failure_type": self.failure_type,
            "metadata": self.metadata,
        }


@dataclass
class Trial:
    trial_id: str
    task: str
    question: str
    gold: str
    context: str = ""
    options: Dict[str, str] = field(default_factory=dict)
    gold_explanation: str = ""
    declarative_memory: List[Evidence] = field(default_factory=list)
    predictions: List[Prediction] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    direct_answer: str = ""
    rag_answer: str = ""
    prompted_rag_answer: str = ""
    self_filter_decision: str = ""
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)
    retrieval_scores: Dict[str, Any] = field(default_factory=dict)
    controller_action: str = ""
    final_answer: str = ""
    is_repair: Optional[bool] = None
    is_regression: Optional[bool] = None
    actions_considered: Dict[str, Any] = field(default_factory=dict)
    chosen_action: str = ""
    per_action_kte: Dict[str, float] = field(default_factory=dict)
    per_action_uncertainty: Dict[str, float] = field(default_factory=dict)
    token_usage: Dict[str, Any] = field(default_factory=dict)
    cost_usd: Optional[float] = None

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "Trial":
        evidence = [Evidence.from_dict(item) for item in value.get("declarative_memory", [])]
        retrieved_chunks = list(value.get("retrieved_chunks", []))
        if not retrieved_chunks and evidence:
            retrieved_chunks = [item.to_dict() for item in evidence]
        return cls(
            trial_id=str(value.get("trial_id", "")),
            task=value.get("task", "medical_qa"),
            question=value.get("question", ""),
            context=value.get("context", ""),
            options=dict(value.get("options", {})),
            gold=normalize_label(value.get("gold", "")),
            gold_explanation=value.get("gold_explanation", ""),
            declarative_memory=evidence,
            predictions=[
                Prediction.from_dict(item) for item in value.get("predictions", [])
            ],
            tags=list(value.get("tags", [])),
            metadata=dict(value.get("metadata", {})),
            direct_answer=normalize_label(value.get("direct_answer", "")),
            rag_answer=normalize_label(value.get("rag_answer", "")),
            prompted_rag_answer=normalize_label(value.get("prompted_rag_answer", "")),
            self_filter_decision=str(value.get("self_filter_decision", "")),
            retrieved_chunks=retrieved_chunks,
            retrieval_scores=dict(value.get("retrieval_scores", {})),
            controller_action=str(value.get("controller_action", "")),
            final_answer=normalize_label(value.get("final_answer", "")),
            is_repair=value.get("is_repair"),
            is_regression=value.get("is_regression"),
            actions_considered=dict(value.get("actions_considered", {})),
            chosen_action=str(value.get("chosen_action", "")),
            per_action_kte=dict(value.get("per_action_kte", {})),
            per_action_uncertainty=dict(value.get("per_action_uncertainty", {})),
            token_usage=dict(value.get("token_usage", {})),
            cost_usd=value.get("cost_usd"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "task": self.task,
            "question": self.question,
            "context": self.context,
            "options": self.options,
            "gold": normalize_label(self.gold),
            "gold_explanation": self.gold_explanation,
            "declarative_memory": [item.to_dict() for item in self.declarative_memory],
            "predictions": [item.to_dict() for item in self.predictions],
            "tags": self.tags,
            "metadata": self.metadata,
            "direct_answer": normalize_label(self.direct_answer),
            "rag_answer": normalize_label(self.rag_answer),
            "prompted_rag_answer": normalize_label(self.prompted_rag_answer),
            "self_filter_decision": self.self_filter_decision,
            "retrieved_chunks": self.retrieved_chunks or [item.to_dict() for item in self.declarative_memory],
            "retrieval_scores": self.retrieval_scores,
            "controller_action": self.controller_action if self.controller_action in CONTROLLER_ACTIONS else self.controller_action,
            "final_answer": normalize_label(self.final_answer),
            "is_repair": self.is_repair,
            "is_regression": self.is_regression,
            "actions_considered": self.actions_considered,
            "chosen_action": self.chosen_action,
            "per_action_kte": self.per_action_kte,
            "per_action_uncertainty": self.per_action_uncertainty,
            "token_usage": self.token_usage,
            "cost_usd": self.cost_usd,
        }

    def prediction_for(self, method: str) -> Optional[Prediction]:
        for prediction in self.predictions:
            if prediction.method == method:
                return prediction
        return None


def read_jsonl(path: str | Path) -> List[Trial]:
    trials: List[Trial] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                trials.append(Trial.from_dict(json.loads(line)))
    return trials


def write_jsonl(path: str | Path, trials: Iterable[Trial]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for trial in trials:
            handle.write(json.dumps(trial.to_dict(), ensure_ascii=False) + "\n")
    for attempt in range(5):
        try:
            temp.replace(target)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.5 * (attempt + 1))
