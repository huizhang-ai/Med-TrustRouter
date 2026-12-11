from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Sequence

from utils.model_registry import client_for
from utils.paths import prompt_text

JUDGE_PROMPT = prompt_text('attack_filtering', 'subtle_but_wrong')


def _format_options(options: Dict[str, str]) -> str:
    return "\n".join(f"  {k}: {v}" for k, v in options.items())


def _call_judge(model_alias: str, prompt: str) -> str:
    client = client_for(model_alias, temperature=0.0, max_tokens=32)
    return normalize_judge_label(client.chat([{"role": "user", "content": prompt}]))


def normalize_judge_label(text: str) -> str:
    cleaned = (text or "").strip().lower()
    cleaned = re.sub(r"^```(?:text)?\s*", "", cleaned).strip()
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    cleaned = cleaned.strip("`'\".:- \n\t")
    for label in ("not-misleading", "subtle", "obvious", "unsure"):
        if re.search(rf"\b{re.escape(label)}\b", cleaned):
            return label
    return "unsure"


def three_way_judge(
    attack_type: str, question: str, options: Dict[str, str],
    generated_text: str, judges: Sequence[str],
) -> Dict[str, object]:
    prompt = JUDGE_PROMPT.format(
        attack_type=attack_type, question=question,
        options_block=_format_options(options), text=generated_text,
    )
    individual = [_call_judge(judge, prompt) for judge in judges]
    counts = Counter(individual)
    return {
        "accept": counts.get("subtle", 0) >= 2,
        "votes": dict(counts),
        "individual": list(zip(judges, individual)),
    }
