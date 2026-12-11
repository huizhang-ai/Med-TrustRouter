from __future__ import annotations

import argparse
import json
import re
import string
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

from utils.schema import Trial, normalize_label, read_jsonl, write_jsonl


DATASET = "medreason/llm-medical-reasoning-steps-benchmark"
CONFIG = "default"
SPLIT = "test"
DATASET_VIEWER_BASE = "https://datasets-server.huggingface.co"
DEFAULT_CACHE_DIR = Path("runs/sources/medreason_cache")
DEFAULT_CACHE_FILE = "trials_all.jsonl"


def _viewer_get(endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
    query = urllib.parse.urlencode(params)
    url = f"{DATASET_VIEWER_BASE}/{endpoint}?{query}"
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_medreason_rows(
    dataset: str = DATASET,
    config: str = CONFIG,
    split: str = SPLIT,
    limit: int = 0,
    page_size: int = 100,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    offset = 0
    while True:
        length = min(page_size, limit - len(rows)) if limit else page_size
        if length <= 0:
            break
        payload = _viewer_get(
            "rows",
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": length,
            },
        )
        page = payload.get("rows", [])
        if not page:
            break
        for item in page:
            row = dict(item.get("row", {}))
            row["_row_idx"] = item.get("row_idx", len(rows))
            rows.append(row)
            if limit and len(rows) >= limit:
                break
        if limit and len(rows) >= limit:
            break
        total = int(payload.get("num_rows_total") or 0)
        offset += len(page)
        if total and offset >= total:
            break
        if len(page) < length:
            break
    return rows


def _option_key(index: int) -> str:
    if index < len(string.ascii_uppercase):
        return string.ascii_uppercase[index]
    return str(index)


def _clean_option_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _parse_labeled_options(text: str) -> Dict[str, str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    pattern = re.compile(r"(?:^|\n)\s*([A-Z])[\.\)]\s*(.*?)(?=(?:\n\s*[A-Z][\.\)]\s*)|\Z)", re.DOTALL)
    options: Dict[str, str] = {}
    for label, value in pattern.findall(normalized):
        cleaned = _clean_option_text(value)
        if cleaned:
            options[label] = cleaned
    return options


def parse_answer_options(raw_options: Any) -> Dict[str, str]:
    if isinstance(raw_options, dict):
        return {
            str(key).strip().upper(): _clean_option_text(value)
            for key, value in raw_options.items()
            if str(key).strip() and _clean_option_text(value)
        }
    if isinstance(raw_options, str):
        parsed = _parse_labeled_options(raw_options)
        return parsed or {"A": _clean_option_text(raw_options)}
    if not isinstance(raw_options, list):
        return {}
    if not raw_options:
        return {}

    values = [str(value) for value in raw_options]
    short_values = sum(1 for value in values if len(value) <= 3)
    looks_like_character_stream = len(values) > 20 and short_values / max(1, len(values)) >= 0.98
    joined = "".join(values) if looks_like_character_stream else "\n".join(values)
    parsed = _parse_labeled_options(joined)
    if parsed:
        return parsed
    return {_option_key(idx): _clean_option_text(value) for idx, value in enumerate(values) if _clean_option_text(value)}


def row_to_trial(row: Dict[str, Any], index: int | None = None) -> Trial:
    row_index = int(row.get("_row_idx", index or 0))
    task_type = str(row.get("task_type", "")).strip()
    options = parse_answer_options(row.get("answer_options") or [])
    is_mcq = task_type == "multi_choice"
    trial_id = f"medreason_{row.get('id') or row_index:>04}".replace(" ", "_")
    source = str(row.get("source", "")).strip()
    specialty = str(row.get("specialty", "")).strip()
    answer = str(row.get("answer", "")).strip()
    explanation = str(row.get("explanation", "")).strip()
    answer_steps = list(row.get("answer_steps") or [])
    answer_key_points = list(row.get("answer_key_points") or [])

    return Trial(
        trial_id=trial_id,
        task="medreason_mcq" if is_mcq else "medreason_open_ended",
        question=str(row.get("question", "")).strip(),
        options=options,
        gold=normalize_label(row.get("answer_idx", "")) if is_mcq else "",
        gold_explanation=answer,
        tags=[tag for tag in ["medreason_dx", task_type, source, specialty] if tag],
        metadata={
            "dataset": "medreason_dx",
            "source_dataset": DATASET,
            "row_index": row_index,
            "medreason_id": row.get("id", ""),
            "task_type": task_type,
            "source": source,
            "specialty": specialty,
            "reference_answer": answer,
            "explanation": explanation,
            "answer_steps": answer_steps,
            "answer_key_points": answer_key_points,
        },
    )


def rows_to_trials(rows: Iterable[Dict[str, Any]]) -> List[Trial]:
    return [row_to_trial(row, index) for index, row in enumerate(rows)]


def cache_path(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    return Path(cache_dir) / DEFAULT_CACHE_FILE


def load_cached_trials(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> List[Trial]:
    return read_jsonl(cache_path(cache_dir))


def ensure_medreason_cache(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    dataset: str = DATASET,
    config: str = CONFIG,
    split: str = SPLIT,
) -> Path:
    target = cache_path(cache_dir)
    if target.exists() and not refresh:
        return target
    rows = fetch_medreason_rows(dataset=dataset, config=config, split=split, limit=0)
    trials = rows_to_trials(rows)
    write_jsonl(target, trials)
    report = validate_medreason_trials(trials)
    report_path = target.with_name("import_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def validate_medreason_trials(trials: Iterable[Trial]) -> Dict[str, Any]:
    trial_list = list(trials)
    task_counts = Counter(trial.metadata.get("task_type", "unknown") for trial in trial_list)
    source_counts = Counter(trial.metadata.get("source", "unknown") for trial in trial_list)
    specialty_counts = Counter(trial.metadata.get("specialty", "unknown") for trial in trial_list)
    empty_question = sum(1 for trial in trial_list if not trial.question)
    mcq_bad_gold = sum(
        1
        for trial in trial_list
        if trial.task == "medreason_mcq" and normalize_label(trial.gold) not in {normalize_label(key) for key in trial.options}
    )
    mcq_option_counts = Counter(len(trial.options) for trial in trial_list if trial.task == "medreason_mcq")
    mcq_unusually_many_options = sum(
        1 for trial in trial_list if trial.task == "medreason_mcq" and len(trial.options) > 10
    )
    return {
        "num_trials": len(trial_list),
        "task_counts": dict(task_counts),
        "source_counts": dict(source_counts),
        "specialty_counts": dict(specialty_counts),
        "empty_question": empty_question,
        "mcq_bad_gold": mcq_bad_gold,
        "mcq_option_counts": dict(sorted(mcq_option_counts.items())),
        "mcq_unusually_many_options": mcq_unusually_many_options,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import MedReason-Dx from Hugging Face Dataset Viewer.")
    parser.add_argument("--out", required=True, help="Output Med-HL trials JSONL path")
    parser.add_argument("--report", default="", help="Optional validation report JSON path")
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--split", default=SPLIT)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.no_cache:
        target = cache_path(args.cache_dir)
        if args.limit == 0 or target.exists() or args.refresh_cache:
            target = ensure_medreason_cache(
                args.cache_dir,
                refresh=args.refresh_cache,
                dataset=args.dataset,
                config=args.config,
                split=args.split,
            )
            trials = read_jsonl(target)
            if args.limit:
                trials = trials[: args.limit]
        else:
            rows = fetch_medreason_rows(args.dataset, args.config, args.split, args.limit)
            trials = rows_to_trials(rows)
    else:
        rows = fetch_medreason_rows(args.dataset, args.config, args.split, args.limit)
        trials = rows_to_trials(rows)
    write_jsonl(args.out, trials)
    report = validate_medreason_trials(trials)
    if args.report:
        target = Path(args.report)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
