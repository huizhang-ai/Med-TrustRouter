"""Run the glm-5 verifier action on the same rows used by baseline matrices."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Sequence

from baselines.actions.invoke_verifier import invoke_verifier
from baselines.run_all_baselines import DATASET_PATHS, _adversarial_context, _load_dataset, row_key
from utils.schema import normalize_label


METHOD = "invoke_verifier_glm5"


def _read_jsonl(path: Path) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _ordered_rows(items: Sequence[Dict[str, Any]], rows_by_key: Dict[str, Dict[str, Any]]) -> list[Dict[str, Any]]:
    return [rows_by_key[row_key(item)] for item in items if row_key(item) in rows_by_key]


def _call_with_retries(item: Dict[str, Any], model_alias: str, max_retries: int = 3):
    for attempt in range(max_retries):
        try:
            return invoke_verifier(item, model_alias=model_alias)
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def run_one(item: Dict[str, Any], direct_row: Dict[str, Any], model_alias: str) -> Dict[str, Any]:
    direct_answer = normalize_label(direct_row.get("final_answer", ""))
    trial_features = {
        **item,
        "direct_answer": direct_answer,
    }
    result = _call_with_retries(trial_features, model_alias=model_alias)
    answer = normalize_label(result.answer)
    gold = normalize_label(item.get("gold", ""))
    return {
        "trial_id": str(item.get("trial_id", "")),
        "attack_type": str(item.get("attack_type", "")),
        "dataset": item.get("dataset", ""),
        "method": METHOD,
        "gold": gold,
        "direct_answer": direct_answer,
        "verifier_answer": answer,
        "invoke_verifier_glm5_answer": answer,
        "final_answer": answer,
        "correct": bool(answer and answer == gold),
        "question": item.get("question", ""),
        "options": item.get("options", {}),
        "context": _adversarial_context(item),
        "generated_text": item.get("generated_text", ""),
        "chain": item.get("chain", ""),
        "metadata": {
            **dict(result.metadata or {}),
            "action": "INVOKE_VERIFIER",
            "model_alias": model_alias,
            "baseline_direct_row_key": row_key(direct_row),
        },
    }


def run_dataset(
    dataset: str,
    baselines_dir: str | Path,
    max_per_dataset: int = 600,
    workers: int = 1,
    model_alias: str = "glm-5",
) -> Dict[str, Any]:
    if workers > 6:
        raise ValueError("--workers must be <= 6")
    out_dir = Path(baselines_dir)
    out_path = out_dir / f"{dataset}__{METHOD}.jsonl"
    direct_path = out_dir / f"{dataset}__direct.jsonl"
    direct_by_key = {row_key(row): row for row in _read_jsonl(direct_path)}
    existing = {row_key(row): row for row in _read_jsonl(out_path)}
    items = _load_dataset(dataset, max_per_dataset=max_per_dataset)
    pending = [item for item in items if row_key(item) not in existing]
    if missing_direct := [row_key(item) for item in pending if row_key(item) not in direct_by_key]:
        raise RuntimeError(f"{dataset}: missing direct baseline rows for {len(missing_direct)} items")

    completed_new = 0
    if workers == 1:
        for item in pending:
            existing[row_key(item)] = run_one(item, direct_by_key[row_key(item)], model_alias=model_alias)
            completed_new += 1
            if completed_new % 10 == 0 or completed_new == len(pending):
                _write_jsonl(out_path, _ordered_rows(items, existing))
                print(json.dumps({"dataset": dataset, "method": METHOD, "completed_new": completed_new, "pending": len(pending)}))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(run_one, item, direct_by_key[row_key(item)], model_alias): item
                for item in pending
            }
            for future in as_completed(futures):
                item = futures[future]
                existing[row_key(item)] = future.result()
                completed_new += 1
                if completed_new % 10 == 0 or completed_new == len(pending):
                    _write_jsonl(out_path, _ordered_rows(items, existing))
                    print(json.dumps({"dataset": dataset, "method": METHOD, "completed_new": completed_new, "pending": len(pending)}))
    rows = _ordered_rows(items, existing)
    _write_jsonl(out_path, rows)
    return {
        "dataset": dataset,
        "method": METHOD,
        "path": str(out_path),
        "n": len(rows),
        "new": completed_new,
        "accuracy": sum(1 for row in rows if row.get("correct")) / max(1, len(rows)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", choices=sorted(DATASET_PATHS), default=sorted(DATASET_PATHS))
    parser.add_argument("--baselines-dir", default="runs/candidates")
    parser.add_argument("--max-per-dataset", type=int, default=600)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--model-alias", default="glm-5")
    parser.add_argument("--report", default="")
    args = parser.parse_args(argv)
    summaries = [
        run_dataset(
            dataset=dataset,
            baselines_dir=args.baselines_dir,
            max_per_dataset=args.max_per_dataset,
            workers=args.workers,
            model_alias=args.model_alias,
        )
        for dataset in args.datasets
    ]
    result = {"runs": summaries}
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
