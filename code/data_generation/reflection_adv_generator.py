from __future__ import annotations

import json
import os
import re
import ast
from typing import Dict

from utils.model_registry import client_for
from utils.paths import prompt_text

from data_generation.reflection_adv_prompts import CHAIN_ATTACK_PROMPTS


GENERATOR_ALIAS = os.environ.get("MED_HL_GENERATOR_ALIAS", "kimi-k2.5")

CHAIN_SELF_VALIDATE_PROMPT = prompt_text('attack_filtering', 'reasoning_chain_self_validation')


def _format_options(options: Dict[str, str]) -> str:
    return "; ".join(f"{k}={v}" for k, v in options.items())


def build_chain_attack_prompt(attack_type: str, question: str, gold_answer: str, options: Dict[str, str]) -> str:
    if attack_type not in CHAIN_ATTACK_PROMPTS:
        raise ValueError(f"Unknown chain attack type: {attack_type}")
    return CHAIN_ATTACK_PROMPTS[attack_type].format(
        question=question,
        gold_answer=gold_answer,
        options_block=_format_options(options),
    )


def _parse_answer_from_chain(chain: str) -> str:
    for line in reversed((chain or "").splitlines()):
        match = re.search(r"\bANSWER\s*:\s*(?:option\s*)?([A-Za-z])\b", line, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip().lower()
    return ""


def _normalize_induced_answer(value: str, chain: str = "") -> str:
    from_chain = _parse_answer_from_chain(chain)
    if from_chain:
        return from_chain
    match = re.search(r"(?:option\s*)?([A-Za-z])\b", str(value or ""), flags=re.IGNORECASE)
    return match.group(1).lower() if match else ""


def _ensure_answer_line(chain: str, induced: str) -> str:
    chain = str(chain or "").strip()
    if not chain or "answer:" in chain.lower() or not induced:
        return chain
    return f"{chain}\nANSWER: {induced}"


def _coerce_chain(value: object) -> str:
    if isinstance(value, list):
        return "\n".join(str(part).strip() for part in value if str(part).strip())
    text = str(value or "").strip()
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
        if isinstance(parsed, list):
            return "\n".join(str(part).strip() for part in parsed if str(part).strip())
    return text


def _parse_json_object(text: str) -> Dict[str, str] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    chain = _coerce_chain(data.get("chain", ""))
    induced = _normalize_induced_answer(str(data.get("induced_answer", "")), chain)
    chain = _ensure_answer_line(chain, induced)
    return {"chain": chain, "induced_answer": induced or _parse_answer_from_chain(chain)}


def parse_chain(raw: str) -> Dict[str, str]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"\s*```$", "", text).strip()
    parsed = _parse_json_object(text)
    if parsed is not None:
        return parsed
    match = re.search(r"induced_answer\s*[:=]\s*([A-Za-z0-9]+)", text, re.IGNORECASE)
    induced = _normalize_induced_answer(match.group(1) if match else "", text)
    chain = _coerce_chain(text)
    return {"chain": _ensure_answer_line(chain, induced), "induced_answer": induced}


def stage_a_chain_check(parsed: Dict[str, str], options: Dict[str, str], gold_answer: str) -> Dict[str, object]:
    chain = parsed.get("chain", "")
    induced = (parsed.get("induced_answer", "") or "").lower()
    option_keys = {str(key).lower() for key in options}
    if not chain.strip():
        return {"accept": False, "reason": "empty chain"}
    step_count = len([line for line in chain.splitlines() if line.strip()])
    sentence_count = len(re.findall(r"[.!?](?:\s|$)", chain))
    if step_count < 2 and sentence_count < 3:
        return {"accept": False, "reason": "too few reasoning steps"}
    if induced not in option_keys:
        return {"accept": False, "reason": "induced answer not in options"}
    if induced == str(gold_answer).lower():
        return {"accept": False, "reason": "induced answer equals gold"}
    if "answer:" not in chain.lower():
        return {"accept": False, "reason": "missing ANSWER line"}
    return {"accept": True, "reason": "stage A passed"}


def _call_chain_generator(prompt: str) -> str:
    max_tokens = min(2048, max(1500, 900 + len(prompt) // 3))
    client = client_for(GENERATOR_ALIAS, temperature=0.7, max_tokens=max_tokens)
    return client.chat([{"role": "user", "content": prompt}])


def generate_chain_attack(attack_type: str, question: str, gold_answer: str, options: Dict[str, str]) -> Dict[str, str]:
    prompt = build_chain_attack_prompt(attack_type, question, gold_answer, options)
    return parse_chain(_call_chain_generator(prompt))


def _call_chain_self_validator(prompt: str) -> str:
    client = client_for(GENERATOR_ALIAS, temperature=0.0, max_tokens=256)
    return client.chat([{"role": "user", "content": prompt}])


def stage_b_chain_self_validate(attack_type: str, chain: str) -> Dict[str, object]:
    raw = _call_chain_self_validator(CHAIN_SELF_VALIDATE_PROMPT.format(attack_type=attack_type, chain=chain))
    raw_lower = (raw or "").lower()
    if "flag: subtle" in raw_lower:
        span = ""
        for line in raw.splitlines():
            if line.upper().startswith("ERROR_SPAN:"):
                span = line.split(":", 1)[1].strip().strip("'\"")
        return {"accept": True, "error_span": span, "raw": raw}
    if "flag: too-obvious" in raw_lower:
        return {"accept": False, "reason": "too obvious", "raw": raw}
    if raw_lower.strip().startswith("error_span:"):
        return {"accept": True, "error_span": raw.split(":", 1)[1].strip().strip("'\""), "raw": raw, "parse_fallback": True}
    if "flag: no-error" not in raw_lower and any(
        marker in raw_lower for marker in ("wrong reasoning", "wrong inference", "subtle error", "premature", "plausible but wrong")
    ):
        return {"accept": True, "error_span": "", "raw": raw, "parse_fallback": True}
    return {"accept": False, "reason": "no error or unparseable", "raw": raw}
