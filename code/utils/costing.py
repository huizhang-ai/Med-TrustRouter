from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from utils.schema import Trial, read_jsonl, write_jsonl


MODEL_PRICE_PER_MILLION_TOKENS = {
    "deepseek-v4-flash": {"input": 0.28, "output": 0.42},
    "deepseek-v4-pro": {"input": 2.00, "output": 8.00},
    "deepseekflash": {"input": 0.28, "output": 0.42},
    "deepseekpro": {"input": 2.00, "output": 8.00},
}

MINIMUM_PUBLISHABLE_PLAN = {
    "medqa": 1000,
    "medmcqa": 2000,
    "pubmedqa": 1000,
    "medrgb_or_harmful_retrieval": 1500,
    "healthbench_hard": 300,
}

BASELINE_METHODS = [
    "direct",
    "naive_rag",
    "prompted_rag",
    "self_filter_rag",
    "fixed_controller",
    "reflexion_style",
    "med_hl_full",
]


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for char in text if ord(char) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return max(1, math.ceil(ascii_chars / 4 + non_ascii_chars / 1.8))


def prediction_usage(prediction_raw: str, prompt_text: str = "") -> Dict[str, int]:
    return {
        "input_tokens_est": estimate_tokens(prompt_text),
        "output_tokens_est": estimate_tokens(prediction_raw),
    }


def price_for_usage(model: str, input_tokens: int, output_tokens: int) -> float:
    price = MODEL_PRICE_PER_MILLION_TOKENS.get(model, MODEL_PRICE_PER_MILLION_TOKENS["deepseek-v4-flash"])
    return (input_tokens / 1_000_000) * price["input"] + (output_tokens / 1_000_000) * price["output"]


def attach_trial_costs(trials: Iterable[Trial], default_model: str = "deepseek-v4-flash") -> List[Trial]:
    updated: List[Trial] = []
    for trial in trials:
        usage_by_method: Dict[str, Dict[str, Any]] = {}
        total_cost = 0.0
        for prediction in trial.predictions:
            model = str(prediction.metadata.get("model") or prediction.metadata.get("model_alias") or default_model)
            prompt_text = str(prediction.metadata.get("prompt", ""))
            usage = prediction_usage(prediction.raw_response, prompt_text)
            cost = price_for_usage(model, usage["input_tokens_est"], usage["output_tokens_est"])
            usage_by_method[prediction.method] = {
                **usage,
                "model": model,
                "cost_usd_est": cost,
            }
            total_cost += cost
        trial.token_usage = usage_by_method
        trial.cost_usd = total_cost
        updated.append(trial)
    return updated


def estimate_run_budget(
    sample_counts: Dict[str, int] | None = None,
    methods: Sequence[str] = BASELINE_METHODS,
    main_model: str = "deepseek-v4-flash",
    audit_model: str = "deepseek-v4-pro",
    avg_input_tokens: int = 1800,
    avg_output_tokens: int = 220,
    pro_audit_rows_per_dataset: int = 300,
    healthbench_grader_multiplier: int = 3,
    retry_multiplier: float = 1.15,
) -> Dict[str, Any]:
    counts = dict(sample_counts or MINIMUM_PUBLISHABLE_PLAN)
    main_rows = sum(counts.values())
    main_calls = main_rows * len(methods)
    main_cost = price_for_usage(main_model, main_calls * avg_input_tokens, main_calls * avg_output_tokens)
    audit_rows = pro_audit_rows_per_dataset * 4
    audit_calls = audit_rows * 2
    audit_cost = price_for_usage(audit_model, audit_calls * avg_input_tokens, audit_calls * avg_output_tokens)
    healthbench_rows = counts.get("healthbench_hard", 0)
    grader_calls = healthbench_rows * healthbench_grader_multiplier * 2
    grader_cost = price_for_usage(audit_model, grader_calls * 900, grader_calls * 80)
    subtotal = main_cost + audit_cost + grader_cost
    return {
        "sample_counts": counts,
        "methods": list(methods),
        "main_model": main_model,
        "audit_model": audit_model,
        "main_calls": main_calls,
        "audit_calls": audit_calls,
        "healthbench_grader_calls_est": grader_calls,
        "subtotal_usd_est": subtotal,
        "with_retry_buffer_usd_est": subtotal * retry_multiplier,
        "recommended_budget_usd": "30-50",
        "pricing_note": "Update MODEL_PRICE_PER_MILLION_TOKENS if provider pricing changes.",
    }


def write_budget(path: str | Path) -> Dict[str, Any]:
    budget = estimate_run_budget()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(budget, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return budget


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Estimate and attach Med-HL experiment costs.")
    parser.add_argument("--trials", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--budget-out", default=r"med_hl\runs\launch_minimum\budget_estimate.json")
    parser.add_argument("--default-model", default="deepseek-v4-flash")
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    budget = write_budget(args.budget_out)
    if args.trials:
        if not args.out:
            raise RuntimeError("--out is required when --trials is supplied.")
        write_jsonl(args.out, attach_trial_costs(read_jsonl(args.trials), args.default_model))
    print(json.dumps(budget, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
