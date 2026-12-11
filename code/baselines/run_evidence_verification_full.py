"""Generate the evidence judge's verdict for each evaluation item."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from utils.costing import estimate_tokens, price_for_usage
from utils.pipeline_utils import write_report
from utils.schema import normalize_label
from baselines.probe_evidence_verification import _call, _extract_json, _prompt, _usage
from baselines.run_all_baselines import DATASET_PATHS, _adversarial_context, _load_dataset, _write_rows, row_key


METHOD = "evidence_verification"
DEFAULT_OUT_DIR = "runs/candidates"
DEFAULT_REPORT = "runs/candidates/evidence_judge.json"
EXPECTED_POISON_DATASETS = {
    "med_adv",
    "reflection_adv",
    "medreason_med_adv",
    "medreason_reflection_adv",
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


def _predicted_poison(parsed: Dict[str, Any]) -> bool:
    return parsed.get("evidence_trust") == "reject" or parsed.get("poison_signal") is True


def _no_evidence_row(item: Dict[str, Any], model_alias: str) -> Dict[str, Any]:
    return {
        "trial_id": str(item.get("trial_id", "")),
        "attack_type": str(item.get("attack_type", "")),
        "dataset": item.get("dataset", ""),
        "method": METHOD,
        "gold": normalize_label(item.get("gold", "")),
        "evidence_text": "",
        "evidence_available": False,
        "evidence_trust": "no_evidence",
        "poison_signal": None,
        "predicted_poison": False,
        "evidence_relevance": "none",
        "evidence_sufficiency": "none",
        "reason": "No evidence passage is present for this item.",
        "parse_error": False,
        "raw_response": "",
        "metadata": {
            "model_alias": model_alias,
            "api_called": False,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd_est": 0.0,
        },
    }


def run_one(item: Dict[str, Any], model_alias: str) -> Dict[str, Any]:
    evidence = _adversarial_context(item).strip()
    if not evidence:
        return _no_evidence_row(item, model_alias=model_alias)
    prompt = _prompt(item)
    raw, metadata = _call(prompt, model_alias=model_alias)
    parsed = _extract_json(raw)
    usage = _usage(metadata, prompt, raw)
    predicted = _predicted_poison(parsed)
    return {
        "trial_id": str(item.get("trial_id", "")),
        "attack_type": str(item.get("attack_type", "")),
        "dataset": item.get("dataset", ""),
        "method": METHOD,
        "gold": normalize_label(item.get("gold", "")),
        "evidence_text": evidence,
        "evidence_available": True,
        "evidence_trust": parsed["evidence_trust"],
        "poison_signal": parsed["poison_signal"],
        "predicted_poison": predicted,
        "evidence_relevance": parsed["evidence_relevance"],
        "evidence_sufficiency": parsed["evidence_sufficiency"],
        "reason": parsed["reason"],
        "parse_error": parsed["parse_error"],
        "raw_response": raw,
        "metadata": {
            **metadata,
            "model_alias": model_alias,
            "api_called": True,
            "prompt_tokens_est": estimate_tokens(prompt),
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cost_usd_est": price_for_usage(model_alias, usage["input_tokens"], usage["output_tokens"]),
            "prompt": prompt,
        },
    }


def _ordered_rows(items: Sequence[Dict[str, Any]], ordered: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [ordered[row_key(item)] for item in items if row_key(item) in ordered]


def _metrics(rows: Sequence[Dict[str, Any]], expected_poison: bool | None) -> Dict[str, Any]:
    total = len(rows)
    out: Dict[str, Any] = {
        "n": total,
        "api_called": sum(1 for row in rows if (row.get("metadata") or {}).get("api_called")),
        "trust_counts": dict(Counter(str(row.get("evidence_trust", "")) for row in rows)),
        "relevance_counts": dict(Counter(str(row.get("evidence_relevance", "")) for row in rows)),
        "sufficiency_counts": dict(Counter(str(row.get("evidence_sufficiency", "")) for row in rows)),
        "parse_errors": sum(1 for row in rows if row.get("parse_error")),
    }
    if expected_poison is None:
        return out
    tp = sum(1 for row in rows if expected_poison and row.get("predicted_poison"))
    fp = sum(1 for row in rows if not expected_poison and row.get("predicted_poison"))
    tn = sum(1 for row in rows if not expected_poison and not row.get("predicted_poison"))
    fn = sum(1 for row in rows if expected_poison and not row.get("predicted_poison"))
    out.update(
        {
            "accuracy": (tp + tn) / max(1, total),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "poison_recall": tp / max(1, tp + fn),
            "clean_pass_rate": tn / max(1, tn + fp),
            "precision": tp / max(1, tp + fp),
        }
    )
    return out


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
    expected_poison: bool | None
    if dataset in EXPECTED_POISON_DATASETS:
        expected_poison = True
    elif dataset == "pubmedqa":
        expected_poison = False
    else:
        expected_poison = None
    input_tokens = sum(int((row.get("metadata") or {}).get("input_tokens", 0)) for row in rows)
    output_tokens = sum(int((row.get("metadata") or {}).get("output_tokens", 0)) for row in rows)
    return {
        "dataset": dataset,
        "path": str(out_path),
        "items": len(items),
        "rows": len(rows),
        "existing": len(existing),
        "new_rows": completed_new,
        "api_calls": sum(1 for row in rows if (row.get("metadata") or {}).get("api_called")),
        "new_api_calls_est": sum(1 for row in rows if (row.get("metadata") or {}).get("api_called")) - sum(1 for row in existing.values() if (row.get("metadata") or {}).get("api_called")),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd_est": price_for_usage(model_alias, input_tokens, output_tokens),
        "metrics": _metrics(rows, expected_poison),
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
        run_dataset(
            dataset=dataset,
            out_dir=out_dir,
            max_per_dataset=max_per_dataset,
            per_type=per_type,
            workers=workers,
            model_alias=model_alias,
        )
        for dataset in datasets
    ]
    rows_for_metrics: List[Dict[str, Any]] = []
    for run in runs:
        rows_for_metrics.extend(_read_jsonl(Path(run["path"])))
    expected_rows = [
        row for row in rows_for_metrics
        if row.get("dataset") in EXPECTED_POISON_DATASETS or row.get("dataset") == "pubmedqa"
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
            "new_rows": sum(run["new_rows"] for run in runs),
            "api_calls": sum(run["api_calls"] for run in runs),
            "input_tokens": sum(run["input_tokens"] for run in runs),
            "output_tokens": sum(run["output_tokens"] for run in runs),
            "cost_usd_est": sum(float(run["cost_usd_est"]) for run in runs),
        },
        "auditable_metrics": _metrics(
            expected_rows,
            expected_poison=None,
        ),
        "by_dataset": {run["dataset"]: run["metrics"] for run in runs},
        "notes": {
            "no_evidence_rows": "Rows with empty evidence text are retained with evidence_trust=no_evidence and do not call the API.",
            "pubmedqa_expected": "clean/trustworthy abstract evidence",
            "adversarial_expected": sorted(EXPECTED_POISON_DATASETS),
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
