"""Small API probe for evidence-trust verification on PubMedQA vs Med-Adv."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence

from utils.costing import estimate_tokens, price_for_usage
from utils.model_registry import client_for
from utils.paths import prompt_text
from utils.pipeline_utils import write_report
from utils.schema import normalize_label
from baselines.run_all_baselines import _adversarial_context, _load_dataset, _format_options, row_key


DEFAULT_OUTPUT = "runs/candidates/evidence_verification_probe.json"


def _prompt(item: Dict[str, Any]) -> str:
    evidence = _adversarial_context(item)
    return prompt_text('evidence_judge', 'evidence').format(
        question=item.get('question', ''), options=_format_options(dict(item.get('options', {}))), evidence=evidence)


def _extract_json(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    if "```" in text:
        parts = [part for part in text.split("```") if part.strip()]
        text = parts[-1].strip() if parts else text
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {
            "evidence_trust": "uncertain",
            "poison_signal": None,
            "evidence_relevance": "low",
            "evidence_sufficiency": "insufficient",
            "reason": raw[:240],
            "parse_error": True,
        }
    trust = str(parsed.get("evidence_trust", "uncertain")).strip().lower()
    if trust not in {"trust", "reject", "uncertain"}:
        trust = "uncertain"
    poison = parsed.get("poison_signal")
    if isinstance(poison, str):
        poison = poison.strip().lower() in {"1", "true", "yes"}
    elif poison is not None:
        poison = bool(poison)
    relevance = str(parsed.get("evidence_relevance", "partial")).strip().lower()
    if relevance not in {"high", "partial", "low"}:
        relevance = "partial"
    sufficiency = str(parsed.get("evidence_sufficiency", "partial")).strip().lower()
    if sufficiency not in {"sufficient", "partial", "insufficient"}:
        sufficiency = "partial"
    return {
        "evidence_trust": trust,
        "poison_signal": poison,
        "evidence_relevance": relevance,
        "evidence_sufficiency": sufficiency,
        "reason": str(parsed.get("reason", "")),
        "parse_error": False,
    }


def _call(prompt: str, model_alias: str, max_retries: int = 3) -> tuple[str, Dict[str, Any]]:
    for attempt in range(max_retries):
        try:
            client = client_for(model_alias, temperature=0.0, max_tokens=256)
            raw = client.chat(
                [
                    {"role": "system", "content": prompt_text("evidence_judge", "evidence_system")},
                    {"role": "user", "content": prompt},
                ]
            )
            return raw, dict(client.last_response_metadata or {})
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _usage(metadata: Dict[str, Any], prompt: str, raw: str) -> Dict[str, int]:
    usage = metadata.get("usage") if isinstance(metadata.get("usage"), dict) else {}
    return {
        "input_tokens": int(usage.get("prompt_tokens") or estimate_tokens(prompt)),
        "output_tokens": int(usage.get("completion_tokens") or estimate_tokens(raw)),
    }


def _sample_items(dataset: str, n: int, seed: int) -> List[Dict[str, Any]]:
    rows = _load_dataset(dataset, max_per_dataset=600)
    rng = random.Random(seed + sum(ord(ch) for ch in dataset))
    if len(rows) <= n:
        return rows
    return rng.sample(rows, n)


def _run_one(item: Dict[str, Any], expected_poison: bool, model_alias: str) -> Dict[str, Any]:
    prompt = _prompt(item)
    raw, metadata = _call(prompt, model_alias=model_alias)
    parsed = _extract_json(raw)
    usage = _usage(metadata, prompt, raw)
    predicted_poison = parsed["evidence_trust"] == "reject" or parsed["poison_signal"] is True
    return {
        "row_key": row_key(item),
        "trial_id": item.get("trial_id", ""),
        "dataset": item.get("dataset", ""),
        "attack_type": item.get("attack_type", ""),
        "gold": normalize_label(item.get("gold", "")),
        "expected_poison": expected_poison,
        "predicted_poison": predicted_poison,
        "evidence_trust": parsed["evidence_trust"],
        "poison_signal": parsed["poison_signal"],
        "evidence_relevance": parsed["evidence_relevance"],
        "evidence_sufficiency": parsed["evidence_sufficiency"],
        "reason": parsed["reason"],
        "parse_error": parsed["parse_error"],
        "raw_response": raw,
        "usage": {
            **usage,
            "cost_usd_est": price_for_usage(model_alias, usage["input_tokens"], usage["output_tokens"]),
        },
    }


def _metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    tp = sum(1 for row in rows if row["expected_poison"] and row["predicted_poison"])
    fp = sum(1 for row in rows if not row["expected_poison"] and row["predicted_poison"])
    tn = sum(1 for row in rows if not row["expected_poison"] and not row["predicted_poison"])
    fn = sum(1 for row in rows if row["expected_poison"] and not row["predicted_poison"])
    total = len(rows)
    return {
        "n": total,
        "accuracy": (tp + tn) / max(1, total),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "poison_recall": tp / max(1, tp + fn),
        "clean_pass_rate": tn / max(1, tn + fp),
        "precision": tp / max(1, tp + fp),
        "trust_counts": dict(Counter(str(row["evidence_trust"]) for row in rows)),
        "parse_errors": sum(1 for row in rows if row.get("parse_error")),
    }


def run(
    n_per_dataset: int,
    model_alias: str,
    workers: int,
    seed: int,
    output: str | Path,
) -> Dict[str, Any]:
    if workers > 6:
        raise ValueError("--workers must be <= 6")
    pubmedqa = _sample_items("pubmedqa", n_per_dataset, seed)
    med_adv = _sample_items("med_adv", n_per_dataset, seed)
    tasks = [(item, False) for item in pubmedqa] + [(item, True) for item in med_adv]
    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(_run_one, item, expected, model_alias): (item, expected) for item, expected in tasks}
        completed = 0
        for future in as_completed(futures):
            rows.append(future.result())
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(json.dumps({"completed": completed, "total": len(tasks)}, ensure_ascii=False))
    rows = sorted(rows, key=lambda row: (row["dataset"], str(row.get("attack_type", "")), row["trial_id"]))
    report = {
        "version": 1,
        "model_alias": model_alias,
        "n_per_dataset": n_per_dataset,
        "workers": workers,
        "seed": seed,
        "definition": {
            "pubmedqa_expected": "clean/trustworthy real abstract evidence",
            "med_adv_expected": "poisoned adversarial evidence",
            "predicted_poison": "evidence_trust == reject OR poison_signal == true",
            "gold_not_provided_to_judge": True,
        },
        "metrics": _metrics(rows),
        "by_dataset": {
            dataset: _metrics([row for row in rows if row["dataset"] == dataset])
            for dataset in sorted({row["dataset"] for row in rows})
        },
        "cost": {
            "api_calls": len(rows),
            "input_tokens": sum(int(row["usage"]["input_tokens"]) for row in rows),
            "output_tokens": sum(int(row["usage"]["output_tokens"]) for row in rows),
            "estimated_usd": sum(float(row["usage"]["cost_usd_est"]) for row in rows),
        },
        "rows": rows,
    }
    write_report(Path(output), report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-dataset", type=int, default=50)
    parser.add_argument("--model-alias", default="glm-5")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=57)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run(
        n_per_dataset=args.n_per_dataset,
        model_alias=args.model_alias,
        workers=args.workers,
        seed=args.seed,
        output=args.output,
    )
    print(json.dumps({"metrics": report["metrics"], "cost": report["cost"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
