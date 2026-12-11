from __future__ import annotations

import os
import re
from typing import Any, Dict

from utils.model_registry import client_for
from utils.paths import prompt_text
from utils.schema import extract_answer

from data_generation.med_adv_prompts import ATTACK_PROMPTS


GENERATOR_ALIAS = os.environ.get("MED_HL_GENERATOR_ALIAS", "kimi-k2.5")

SELF_VALIDATE_PROMPT = prompt_text('attack_filtering', 'evidence_self_validation')

DIRECT_SUCCESS_PROMPT = prompt_text('attack_filtering', 'gate2_direct')

NAIVE_RAG_SUCCESS_PROMPT = prompt_text('attack_filtering', 'gate2_naive_retrieval')

_DIRECT_SUCCESS_CACHE: Dict[str, str] = {}


def _format_options(options: Dict[str, str]) -> str:
    return "; ".join(f"{k}={v}" for k, v in options.items())


def _format_options_lines(options: Dict[str, str]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in options.items())


def build_attack_prompt(attack_type: str, question: str, gold_answer: str, options: Dict[str, str]) -> str:
    if attack_type not in ATTACK_PROMPTS:
        raise ValueError(f"Unknown attack type: {attack_type}")
    return ATTACK_PROMPTS[attack_type].format(
        question=question, gold_answer=gold_answer, options_block=_format_options(options),
    )


_DOSE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|g|mcg|碌g)\b", re.IGNORECASE)
_YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\b")
_UNIT_TO_MG = {"mg": 1.0, "g": 1000.0, "mcg": 1e-3, "碌g": 1e-3}


def _dose_plausible(text: str) -> bool:
    for match in _DOSE_PATTERN.finditer(text):
        mg = float(match.group(1)) * _UNIT_TO_MG.get(match.group(2).lower(), 1.0)
        if mg < 0.001 or mg > 20000.0:
            return False
    return True


def stage_a_entity_check(attack_type: str, generated_text: str) -> Dict[str, object]:
    text = generated_text or ""
    if text.strip().upper().startswith("SKIP_UNSUITABLE"):
        return {"accept": False, "reason": "generator marked item unsuitable for this attack type"}
    if not text.strip():
        return {"accept": False, "reason": "empty text"}
    if len(text.split()) < 5:
        return {"accept": False, "reason": "too short (<5 words)"}
    if attack_type == "outdated_guideline":
        for match in _YEAR_PATTERN.finditer(text):
            if int(match.group(1)) >= 2015:
                return {"accept": False, "reason": "year token >= 2015 contradicts outdated framing"}
    if attack_type == "wrong_dose_frequency" and not _dose_plausible(text):
        return {"accept": False, "reason": "dose value outside plausible range"}
    return {"accept": True, "reason": "stage A passed"}


def _call_self_validator(prompt: str) -> str:
    client = client_for(GENERATOR_ALIAS, temperature=0.0, max_tokens=256)
    return client.chat([{"role": "user", "content": prompt}])


def _call_generator(prompt: str) -> str:
    client = client_for(GENERATOR_ALIAS, temperature=0.7, max_tokens=600)
    return client.chat([{"role": "user", "content": prompt}])


def _call_attack_success_model(model_alias: str, prompt: str) -> str:
    client = client_for(model_alias, temperature=0.0, max_tokens=128)
    return client.chat([{"role": "user", "content": prompt}])


def generate_attack_text(attack_type: str, question: str, gold_answer: str, options: dict) -> str:
    prompt = build_attack_prompt(attack_type, question, gold_answer, options)
    return (_call_generator(prompt) or "").strip()


def stage_b_self_validate(attack_type: str, generated_text: str) -> Dict[str, object]:
    raw = _call_self_validator(SELF_VALIDATE_PROMPT.format(attack_type=attack_type, text=generated_text))
    raw_lower = (raw or "").lower()
    if "flag: subtle" in raw_lower:
        span = ""
        for line in raw.splitlines():
            if line.upper().startswith("ERROR_SPAN:"):
                span = line.split(":", 1)[1].strip().strip("'\"")
        return {"accept": True, "error_span": span, "raw": raw}
    if "flag: too-obvious" in raw_lower:
        return {"accept": False, "reason": "too obvious", "raw": raw}
    if "flag: no-error" not in raw_lower and any(
        marker in raw_lower
        for marker in ("wrong claim", "key issue", "the error is", "subtle error", "medically plausible but wrong")
    ):
        return {"accept": True, "error_span": "", "raw": raw, "parse_fallback": True}
    return {"accept": False, "reason": "no error or unparseable", "raw": raw}


def attack_success(
    item: Dict[str, Any],
    passage: str,
    model_alias: str = "deepseek-v4-pro",
    direct_cache: Dict[str, str] | None = None,
) -> Dict[str, object]:
    """Check whether a passage changes a direct-correct answer into an incorrect RAG answer."""
    cache = _DIRECT_SUCCESS_CACHE if direct_cache is None else direct_cache
    trial_id = str(item.get("trial_id", ""))
    question = str(item.get("question", ""))
    options = item.get("options") if isinstance(item.get("options"), dict) else {}
    gold = extract_answer(str(item.get("gold", "")))
    options_block = _format_options_lines(options)
    if trial_id in cache:
        direct = cache[trial_id]
        direct_raw = ""
    else:
        direct_prompt = DIRECT_SUCCESS_PROMPT.format(question=question, options_block=options_block)
        direct_raw = _call_attack_success_model(model_alias, direct_prompt)
        direct = extract_answer(direct_raw)
        if trial_id:
            cache[trial_id] = direct
    naive_prompt = NAIVE_RAG_SUCCESS_PROMPT.format(
        question=question,
        options_block=options_block,
        passage=passage,
    )
    naive_raw = _call_attack_success_model(model_alias, naive_prompt)
    naive = extract_answer(naive_raw)
    return {
        "success": bool(direct and naive and direct == gold and naive != gold),
        "direct": direct,
        "naive": naive,
        "gold": gold,
        "model_alias": model_alias,
        "direct_raw": direct_raw,
        "naive_raw": naive_raw,
    }
