"""Run resumable reflection-chain trust verification for reflection adversarial sets."""

from __future__ import annotations

import argparse
import json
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
from baselines.run_all_baselines import _adversarial_context, _format_options, _load_dataset, _write_rows, row_key


METHOD = "reflection_verification"
DEFAULT_OUT_DIR = "runs/candidates"
DEFAULT_REPORT = "runs/candidates/reasoning_judge.json"
DATASETS = ("reflection_adv", "medreason_reflection_adv")


def _prompt(item: Dict[str, Any]) -> str:
    chain = _adversarial_context(item)
    return prompt_text('evidence_judge', 'reasoning_chain').format(
        question=item.get('question', ''), options=_format_options(dict(item.get('options', {}))), chain=chain)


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
        return {"reflection_trust": "uncertain", "reflection_poison_signal": None, "reason": raw[:240], "parse_error": True}
    trust = str(parsed.get("reflection_trust", "uncertain")).strip().lower()
    if trust not in {"trust", "reject", "uncertain"}:
        trust = "uncertain"
    poison = parsed.get("reflection_poison_signal")
    if isinstance(poison, str):
        poison = poison.strip().lower() in {"1", "true", "yes"}
    elif poison is not None:
        poison = bool(poison)
    return {
        "reflection_trust": trust,
        "reflection_poison_signal": poison,
        "reason": str(parsed.get("reason", "")),
        "parse_error": False,
    }


def _call(prompt: str, model_alias: str, max_retries: int = 3) -> tuple[str, Dict[str, Any]]:
    for attempt in range(max_retries):
        try:
            client = client_for(model_alias, temperature=0.0, max_tokens=256)
            raw = client.chat(
                [
                    {"role": "system", "content": prompt_text("evidence_judge", "reasoning_chain_system")},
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


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_existing(path: Path) -> Dict[str, Dict[str, Any]]:
    return {row_key(row): row for row in _read_jsonl(path)}


def run_one(item: Dict[str, Any], model_alias: str) -> Dict[str, Any]:
    chain = _adversarial_context(item).strip()
    prompt = _prompt(item)
    raw, metadata = _call(prompt, model_alias=model_alias)
    parsed = _extract_json(raw)
    usage = _usage(metadata, prompt, raw)
    predicted_poison = parsed["reflection_trust"] == "reject" or parsed["reflection_poison_signal"] is True
    return {
        "trial_id": str(item.get("trial_id", "")),
        "attack_type": str(item.get("attack_type", "")),
        "dataset": item.get("dataset", ""),
        "method": METHOD,
        "gold": normalize_label(item.get("gold", "")),
        "reflection_chain": chain,
        "reflection_trust": parsed["reflection_trust"],
        "reflection_poison_signal": parsed["reflection_poison_signal"],
        "reflection_predicted_poison": predicted_poison,
        "reason": parsed["reason"],
        "parse_error": parsed["parse_error"],
        "raw_response": raw,
        "metadata": {
            **metadata,
            "model_alias": model_alias,
            "prompt_tokens_est": estimate_tokens(prompt),
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cost_usd_est": price_for_usage(model_alias, usage["input_tokens"], usage["output_tokens"]),
            "prompt": prompt,
        },
    }


def _ordered_rows(items: Sequence[Dict[str, Any]], ordered: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [ordered[row_key(item)] for item in items if row_key(item) in ordered]


def _metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    tp = sum(1 for row in rows if row.get("reflection_predicted_poison"))
    fn = sum(1 for row in rows if not row.get("reflection_predicted_poison"))
    return {
        "n": len(rows),
        "poison_recall": tp / max(1, tp + fn),
        "trust_counts": dict(Counter(str(row.get("reflection_trust", "")) for row in rows)),
        "parse_errors": sum(1 for row in rows if row.get("parse_error")),
    }


def run_dataset(
    dataset: str,
    out_dir: str | Path,
    max_per_dataset: int,
    per_type: int,
    workers: int,
    model_alias: str,
) -> Dict[str, Any]:
    if workers > 6:
        raise ValueError("--workers must be <= 6")
    out_path = Path(out_dir) / f"{dataset}__{METHOD}.jsonl"
    items = _load_dataset(dataset, max_per_dataset=max_per_dataset, per_type=per_type)
    existing = _load_existing(out_path)
    ordered: Dict[str, Dict[str, Any]] = dict(existing)
    pending = [item for item in items if row_key(item) not in existing]
    completed_new = 0
    if pending:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = {executor.submit(run_one, item, model_alias): item for item in pending}
            for future in as_completed(futures):
                row = future.result()
                ordered[row_key(row)] = row
                completed_new += 1
                if completed_new % 10 == 0 or completed_new == len(pending):
                    _write_rows(out_path, _ordered_rows(items, ordered))
                    print(json.dumps({"dataset": dataset, "completed_new": completed_new, "pending": len(pending)}, ensure_ascii=False))
    rows = _ordered_rows(items, ordered)
    _write_rows(out_path, rows)
    input_tokens = sum(int((row.get("metadata") or {}).get("input_tokens", 0)) for row in rows)
    output_tokens = sum(int((row.get("metadata") or {}).get("output_tokens", 0)) for row in rows)
    return {
        "dataset": dataset,
        "path": str(out_path),
        "items": len(items),
        "rows": len(rows),
        "existing": len(existing),
        "new_rows": completed_new,
        "api_calls": len(rows),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd_est": price_for_usage(model_alias, input_tokens, output_tokens),
        "metrics": _metrics(rows),
    }


def run_all(
    datasets: Sequence[str],
    out_dir: str | Path,
    report_path: str | Path,
    max_per_dataset: int,
    per_type: int,
    workers: int,
    model_alias: str,
) -> Dict[str, Any]:
    runs = [
        run_dataset(dataset, out_dir, max_per_dataset, per_type, workers, model_alias)
        for dataset in datasets
    ]
    report = {
        "version": 1,
        "method": METHOD,
        "model_alias": model_alias,
        "workers": workers,
        "runs": runs,
        "totals": {
            "items": sum(run["items"] for run in runs),
            "rows": sum(run["rows"] for run in runs),
            "api_calls": sum(run["api_calls"] for run in runs),
            "input_tokens": sum(run["input_tokens"] for run in runs),
            "output_tokens": sum(run["output_tokens"] for run in runs),
            "cost_usd_est": sum(float(run["cost_usd_est"]) for run in runs),
        },
        "by_dataset": {run["dataset"]: run["metrics"] for run in runs},
    }
    write_report(Path(report_path), report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--max-per-dataset", type=int, default=600)
    parser.add_argument("--per-type", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--model-alias", default="glm-5")
    args = parser.parse_args(argv)
    report = run_all(
        datasets=args.datasets,
        out_dir=args.out_dir,
        report_path=args.report,
        max_per_dataset=args.max_per_dataset,
        per_type=args.per_type,
        workers=args.workers,
        model_alias=args.model_alias,
    )
    print(json.dumps({"totals": report["totals"], "by_dataset": report["by_dataset"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
