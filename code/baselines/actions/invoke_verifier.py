import os
import re
from typing import Any, Dict

from utils.llm_client import LLMTruncationError
from utils.model_registry import client_for

from baselines.actions.base import ActionResult
from baselines.actions.prompts import VERIFIER_PROMPT


VERIFIER_ALIAS = os.environ.get("MED_HL_VERIFIER_ALIAS", "glm-5")


_VERDICT_PATTERN = re.compile(
    r"VERDICT:\s*(CORRECT|INCORRECT|UNSURE)(?:;\s*CORRECT_OPTION=([a-zA-Z0-9]+))?",
    re.IGNORECASE,
)


def _format_options(options: Dict[str, str]) -> str:
    return "\n".join(f" {key}: {value}" for key, value in options.items())


def _parse_verdict(raw: str) -> Dict[str, str]:
    match = _VERDICT_PATTERN.search(raw)
    if not match:
        return {"verdict": "UNSURE", "correct_option": ""}
    verdict = match.group(1).upper()
    correct_option = (match.group(2) or "").lower()
    return {"verdict": verdict, "correct_option": correct_option}


def _call_verifier_llm(prompt: str, model_alias: str | None = None) -> str:
    client = client_for(model_alias or VERIFIER_ALIAS, temperature=0.0, max_tokens=1024, truncation_retries=2)
    try:
        return client.chat([{"role": "user", "content": prompt}])
    except LLMTruncationError as exc:
        if exc.partial_text.strip():
            return exc.partial_text
        raise


def invoke_verifier(trial_features: Dict[str, Any], model_alias: str | None = None) -> ActionResult:
    verifier_alias = model_alias or VERIFIER_ALIAS
    direct = str(trial_features.get("direct_answer", ""))
    question = str(trial_features.get("question", ""))
    options = dict(trial_features.get("options", {}))
    prompt = VERIFIER_PROMPT.format(
        direct_answer=direct,
        question=question,
        options_block=_format_options(options),
    )
    raw = _call_verifier_llm(prompt, model_alias=verifier_alias)
    parsed = _parse_verdict(raw)
    verdict = parsed["verdict"]
    correct_option = parsed["correct_option"]
    option_keys = {str(key).lower() for key in options}
    if verdict == "INCORRECT" and correct_option in option_keys:
        return ActionResult(
            answer=correct_option,
            confidence=0.7,
            rationale=f"verifier flagged incorrect; overriding with {correct_option}",
            metadata={"action": "INVOKE_VERIFIER", "verdict": "INCORRECT", "raw": raw, "model_alias": verifier_alias},
        )
    return ActionResult(
        answer=direct,
        confidence=0.9 if verdict == "CORRECT" else 0.5,
        rationale=f"verifier verdict: {verdict}",
        metadata={"action": "INVOKE_VERIFIER", "verdict": verdict, "raw": raw, "model_alias": verifier_alias},
    )
