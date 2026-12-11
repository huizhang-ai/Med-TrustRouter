"""Collect direct-answer self-consistency confidence for saved Med-HL datasets."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from utils.costing import estimate_tokens, price_for_usage
from utils.model_registry import client_for
from utils.paths import prompt_text
from utils.pipeline_utils import write_report
from utils.schema import extract_answer, normalize_label
from baselines.run_all_baselines import DATASET_PATHS, MAIN_MODEL_ALIAS, _adversarial_context, _load_dataset, _write_rows, build_prompt, row_key


METHOD = "direct_selfconsistency"
DEFAULT_OUT_DIR = "runs/candidates"
DEFAULT_REPORT = "runs/candidates/selfconsistency.json"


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


def _load_existing(path: Path, samples: int) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    for row in _read_jsonl(path):
        if len(row.get("sample_answers", [])) >= samples:
            rows[row_key(row)] = row
    return rows


def _call_direct(prompt: str, model_alias: str, temperature: float, max_retries: int = 3) -> tuple[str, Dict[str, Any]]:
    for attempt in range(max_retries):
        try:
            client = client_for(model_alias, temperature=temperature, max_tokens=512)
            raw = client.chat(
                [
                    {"role": "system", "content": prompt_text("knowledge_actions", "solver_system")},
                    {"role": "user", "content": prompt},
                ]
            )
            return raw, dict(client.last_response_metadata or {})
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _normalized_entropy(labels: Sequence[str], option_count: int) -> float:
    if not labels:
        return 0.0
    counts = Counter(label or "__invalid__" for label in labels)
    total = sum(counts.values())
    entropy = -sum((count / total) * math.log(count / total) for count in counts.values())
    denom = math.log(max(2, option_count, len(counts)))
    return min(1.0, entropy / denom) if denom > 0 else 0.0


def _usage(metadata: Dict[str, Any], prompt: str, raw: str) -> Dict[str, int]:
    usage = metadata.get("usage") if isinstance(metadata.get("usage"), dict) else {}
    return {
        "input_tokens": int(usage.get("prompt_tokens") or estimate_tokens(prompt)),
        "output_tokens": int(usage.get("completion_tokens") or estimate_tokens(raw)),
    }


def run_one(
    item: Dict[str, Any],
    model_alias: str,
    samples: int,
    temperature: float,
    dry_run: bool = False,
) -> Dict[str, Any]:
    prompt = build_prompt(item, "direct")
    raw_responses: List[str] = []
    sample_answers: List[str] = []
    response_metadata: List[Dict[str, Any]] = []
    input_tokens = 0
    output_tokens = 0
    for sample_index in range(samples):
        if dry_run:
            raw = json.dumps({"answer": normalize_label(item.get("gold", "")), "reason": "dry run"})
            metadata: Dict[str, Any] = {"dry_run": True, "sample_index": sample_index}
        else:
            raw, metadata = _call_direct(prompt, model_alias=model_alias, temperature=temperature)
        answer = extract_answer(raw)
        usage = _usage(metadata, prompt, raw)
        input_tokens += usage["input_tokens"]
        output_tokens += usage["output_tokens"]
        raw_responses.append(raw)
        sample_answers.append(answer)
        response_metadata.append(metadata)

    counts = Counter(answer or "__invalid__" for answer in sample_answers)
    majority_token, majority_count = max(counts.items(), key=lambda kv: (kv[1], kv[0] != "__invalid__", kv[0]))
    majority = "" if majority_token == "__invalid__" else majority_token
    options = item.get("options") if isinstance(item.get("options"), dict) else {}
    confidence = majority_count / max(1, samples)
    entropy = _normalized_entropy(sample_answers, option_count=len(options))
    gold = normalize_label(item.get("gold", ""))
    return {
        "trial_id": str(item.get("trial_id", "")),
        "attack_type": str(item.get("attack_type", "")),
        "dataset": item.get("dataset", ""),
        "split": item.get("split", ""),
        "method": METHOD,
        "gold": gold,
        "question": str(item.get("question", "")),
        "options": options,
        "context": _adversarial_context(item),
        "generated_text": item.get("generated_text", ""),
        "chain": item.get("chain", ""),
        "sample_answers": sample_answers,
        "raw_responses": raw_responses,
        "selfconsistency_majority": majority,
        "final_answer": majority,
        "direct_confidence": confidence,
        "direct_vote_entropy": entropy,
        "correct": bool(majority and majority == gold),
        "metadata": {
            "model_alias": model_alias,
            "temperature": temperature,
            "samples": samples,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd_est": price_for_usage(model_alias, input_tokens, output_tokens),
            "prompt_tokens_est": estimate_tokens(prompt),
            "prompt": prompt,
            "responses": response_metadata,
        },
    }


def _ordered_rows(items: Sequence[Dict[str, Any]], ordered: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [ordered[row_key(item)] for item in items if row_key(item) in ordered]


def run_dataset(
    dataset: str,
    out_dir: str | Path,
    max_per_dataset: int,
    per_type: int,
    workers: int,
    model_alias: str,
    samples: int,
    temperature: float,
    dry_run: bool = False,
) -> Dict[str, Any]:
    if workers > 6:
        raise ValueError("--workers must be <= 6")
    if dataset not in DATASET_PATHS:
        raise ValueError(f"unknown dataset: {dataset}")
    out_path = Path(out_dir) / f"{dataset}__{METHOD}.jsonl"
    items = _load_dataset(dataset, max_per_dataset=max_per_dataset, per_type=per_type)
    existing = _load_existing(out_path, samples=samples)
    ordered: Dict[str, Dict[str, Any]] = dict(existing)
    pending = [item for item in items if row_key(item) not in existing]
    expected_calls = len(items) * samples
    max_calls = int(math.ceil(expected_calls * 1.5))
    completed_new = 0
    new_calls = 0

    def task(item: Dict[str, Any]) -> Dict[str, Any]:
        return run_one(item, model_alias=model_alias, samples=samples, temperature=temperature, dry_run=dry_run)

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = {executor.submit(task, item): item for item in pending}
            for future in as_completed(futures):
                row = future.result()
                ordered[row_key(row)] = row
                completed_new += 1
                new_calls += samples
                if new_calls > max_calls:
                    raise RuntimeError(f"stopping: call budget exceeded for {dataset}: {new_calls}>{max_calls}")
                if completed_new % 10 == 0 or completed_new == len(pending):
                    _write_rows(out_path, _ordered_rows(items, ordered))
                    print(
                        json.dumps(
                            {
                                "dataset": dataset,
                                "completed_new": completed_new,
                                "pending": len(pending),
                                "rows_total": len(ordered),
                            },
                            ensure_ascii=False,
                        )
                    )
    rows = _ordered_rows(items, ordered)
    _write_rows(out_path, rows)
    input_tokens = sum(int((row.get("metadata") or {}).get("input_tokens", 0)) for row in rows)
    output_tokens = sum(int((row.get("metadata") or {}).get("output_tokens", 0)) for row in rows)
    return {
        "dataset": dataset,
        "path": str(out_path),
        "items": len(items),
        "existing_complete": len(existing),
        "new_rows": completed_new,
        "rows": len(rows),
        "samples": samples,
        "expected_calls": expected_calls,
        "new_calls": new_calls,
        "total_calls_represented": len(rows) * samples,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd_est": price_for_usage(model_alias, input_tokens, output_tokens),
    }


def run_all(
    datasets: Sequence[str],
    out_dir: str | Path,
    report_path: str | Path,
    max_per_dataset: int,
    per_type: int,
    workers: int,
    model_alias: str,
    samples: int,
    temperature: float,
    dry_run: bool = False,
) -> Dict[str, Any]:
    runs = [
        run_dataset(
            dataset=dataset,
            out_dir=out_dir,
            max_per_dataset=max_per_dataset,
            per_type=per_type,
            workers=workers,
            model_alias=model_alias,
            samples=samples,
            temperature=temperature,
            dry_run=dry_run,
        )
        for dataset in datasets
    ]
    report = {
        "version": 1,
        "method": METHOD,
        "model_alias": model_alias,
        "temperature": temperature,
        "samples": samples,
        "workers": workers,
        "dry_run": dry_run,
        "runs": runs,
        "totals": {
            "items": sum(run["items"] for run in runs),
            "rows": sum(run["rows"] for run in runs),
            "new_rows": sum(run["new_rows"] for run in runs),
            "expected_calls": sum(run["expected_calls"] for run in runs),
            "new_calls": sum(run["new_calls"] for run in runs),
            "total_calls_represented": sum(run["total_calls_represented"] for run in runs),
            "input_tokens": sum(run["input_tokens"] for run in runs),
            "output_tokens": sum(run["output_tokens"] for run in runs),
            "cost_usd_est": sum(float(run["cost_usd_est"]) for run in runs),
        },
    }
    write_report(Path(report_path), report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_PATHS))
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--max-per-dataset", type=int, default=600)
    parser.add_argument("--per-type", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--model-alias", default=MAIN_MODEL_ALIAS)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    report = run_all(
        datasets=args.datasets,
        out_dir=args.out_dir,
        report_path=args.report,
        max_per_dataset=args.max_per_dataset,
        per_type=args.per_type,
        workers=args.workers,
        model_alias=args.model_alias,
        samples=args.samples,
        temperature=args.temperature,
        dry_run=args.dry_run,
    )
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
