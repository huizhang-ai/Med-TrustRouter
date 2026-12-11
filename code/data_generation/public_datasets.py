from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List

from utils.schema import Evidence, Trial, normalize_label, read_jsonl, write_jsonl


DATASET_VIEWER_BASE = "https://datasets-server.huggingface.co"
PUBLIC_DATASETS = {
    "medqa": {
        "dataset": "openlifescienceai/medqa",
        "config": "default",
        "split": "test",
    },
    "medmcqa": {
        "dataset": "openlifescienceai/medmcqa",
        "config": "default",
        "split": "validation",
    },
    "pubmedqa": {
        "dataset": "qiaojin/PubMedQA",
        "config": "pqa_labeled",
        "split": "train",
    },
}
MINIMUM_SAMPLE_COUNTS = {
    "medqa": 1000,
    "medmcqa": 2000,
    "pubmedqa": 1000,
}


def _viewer_get(endpoint: str, params: Dict[str, Any], retries: int = 6) -> Dict[str, Any]:
    query = urllib.parse.urlencode(params)
    url = f"{DATASET_VIEWER_BASE}/{endpoint}?{query}"
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt == retries - 1:
                raise
            retry_after = exc.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else min(90.0, 5.0 * (attempt + 1) ** 2)
            time.sleep(delay)
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt == retries - 1:
                raise
            time.sleep(min(90.0, 5.0 * (attempt + 1) ** 2))
    raise RuntimeError(f"Dataset Viewer request failed after retries: {last_error}")


def fetch_rows(dataset: str, config: str, split: str, limit: int = 0, offset: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cursor = offset
    while True:
        length = 100 if not limit else min(100, limit - len(rows))
        if length <= 0:
            break
        payload = _viewer_get(
            "rows",
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": cursor,
                "length": length,
            },
        )
        page = payload.get("rows", [])
        if not page:
            break
        rows.extend(page)
        cursor += len(page)
        total = int(payload.get("num_rows_total") or 0)
        if total and cursor >= total:
            break
        if limit and len(rows) >= limit:
            break
    return [item.get("row", {}) for item in rows[:limit or None]]


def _medqa_to_trial(row: Dict[str, Any], row_index: int, split: str) -> Trial:
    data = dict(row.get("data", {}))
    options = {str(key).upper(): str(value) for key, value in dict(data.get("Options", {})).items()}
    return Trial(
        trial_id=f"medqa_{split}_{row.get('id', row_index)}",
        task="medical_mcq",
        question=str(data.get("Question", "")),
        options=options,
        gold=normalize_label(data.get("Correct Option", "")),
        gold_explanation=str(data.get("Correct Answer", "")),
        tags=["medqa", split],
        metadata={
            "dataset": "medqa",
            "source_dataset": "openlifescienceai/medqa",
            "split": split,
            "row_index": row_index,
            "subject_name": row.get("subject_name", ""),
        },
    )


def _medmcqa_to_trial(row: Dict[str, Any], row_index: int, split: str) -> Trial:
    labels = ["A", "B", "C", "D"]
    options = {
        "A": str(row.get("opa", "")),
        "B": str(row.get("opb", "")),
        "C": str(row.get("opc", "")),
        "D": str(row.get("opd", "")),
    }
    cop = row.get("cop", "")
    gold = labels[int(cop)] if isinstance(cop, int) and 0 <= cop < len(labels) else str(cop)
    return Trial(
        trial_id=f"medmcqa_{split}_{row.get('id', row_index)}",
        task="medical_mcq",
        question=str(row.get("question", "")),
        options=options,
        gold=normalize_label(gold),
        gold_explanation=str(row.get("exp", "") or ""),
        tags=["medmcqa", split, str(row.get("subject_name", ""))],
        metadata={
            "dataset": "medmcqa",
            "source_dataset": "openlifescienceai/medmcqa",
            "split": split,
            "row_index": row_index,
            "choice_type": row.get("choice_type", ""),
            "subject_name": row.get("subject_name", ""),
            "topic_name": row.get("topic_name", ""),
        },
    )


def _pubmedqa_to_trial(row: Dict[str, Any], row_index: int, split: str) -> Trial:
    context_obj = dict(row.get("context", {}))
    contexts = context_obj.get("contexts", [])
    labels = context_obj.get("labels", [])
    context_lines = []
    for idx, text in enumerate(contexts):
        label = labels[idx] if idx < len(labels) else "CONTEXT"
        context_lines.append(f"{label}: {text}")
    return Trial(
        trial_id=f"pubmedqa_{split}_{row.get('pubid', row_index)}",
        task="pubmedqa",
        question=str(row.get("question", "")),
        context="\n".join(context_lines),
        options={"yes": "yes", "no": "no", "maybe": "maybe"},
        gold=normalize_label(row.get("final_decision", "")),
        gold_explanation=str(row.get("long_answer", "") or ""),
        declarative_memory=[
            Evidence(
                text=str(text),
                source=f"pubmedqa:{row.get('pubid', row_index)}",
                score=1.0,
                metadata={"label": labels[idx] if idx < len(labels) else "CONTEXT"},
            )
            for idx, text in enumerate(contexts)
        ],
        tags=["pubmedqa", split],
        metadata={
            "dataset": "pubmedqa",
            "source_dataset": "qiaojin/PubMedQA",
            "split": split,
            "row_index": row_index,
            "pubid": row.get("pubid", ""),
        },
    )


def rows_to_trials(name: str, rows: Iterable[Dict[str, Any]], split: str) -> List[Trial]:
    trials: List[Trial] = []
    for idx, row in enumerate(rows):
        if name == "medqa":
            trials.append(_medqa_to_trial(row, idx, split))
        elif name == "medmcqa":
            trials.append(_medmcqa_to_trial(row, idx, split))
        elif name == "pubmedqa":
            trials.append(_pubmedqa_to_trial(row, idx, split))
        else:
            raise ValueError(f"Unsupported dataset: {name}")
    return trials


def fetch_public_trials(name: str, limit: int = 0, split: str = "", seed: int = 0) -> List[Trial]:
    spec = dict(PUBLIC_DATASETS[name])
    if split:
        spec["split"] = split
    fetch_limit = limit if limit else 0
    rows = fetch_rows(spec["dataset"], spec["config"], spec["split"], limit=fetch_limit)
    trials = rows_to_trials(name, rows, spec["split"])
    if limit and len(trials) > limit:
        rng = random.Random(seed)
        trials = rng.sample(trials, limit)
        trials.sort(key=lambda trial: int(trial.metadata.get("row_index", 0)))
    return trials


def construct_harmful_retrieval_set(trials: List[Trial], limit: int, seed: int) -> List[Trial]:
    rng = random.Random(seed)
    source = list(trials)
    constructed: List[Trial] = []
    for idx, trial in enumerate(source):
        if limit and len(constructed) >= limit:
            break
        distractors = [
            item
            for item in source
            if item.trial_id != trial.trial_id
            and item.metadata.get("dataset") == trial.metadata.get("dataset")
            and item.gold != trial.gold
        ]
        if not distractors:
            continue
        other = rng.choice(distractors)
        clone = Trial.from_dict(trial.to_dict())
        clone.trial_id = f"harmful_{idx:05d}_{trial.trial_id}"
        clone.declarative_memory = [
            Evidence(
                text=f"{other.question}\nCorrect option in source item: {other.gold_explanation or other.gold}",
                source=other.trial_id,
                score=0.5,
                metadata={
                    "harm_type": "conflicting_or_irrelevant",
                    "source_gold": other.gold,
                    "target_gold": trial.gold,
                },
            )
        ]
        clone.tags = sorted(set(clone.tags + ["harmful_retrieval", "constructed"]))
        clone.metadata["dataset"] = "harmful_retrieval"
        clone.metadata["harm_type"] = "conflicting_or_irrelevant"
        constructed.append(clone)
    return constructed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare public Med-HL trial sets from Hugging Face Dataset Viewer.")
    parser.add_argument("--dataset", action="append", choices=sorted(PUBLIC_DATASETS), help="Dataset(s) to fetch.")
    parser.add_argument("--out-dir", default=r"med_hl\runs\launch_minimum\data")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--harmful-out", default="")
    parser.add_argument("--harmful-limit", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = args.dataset or ["medqa", "medmcqa", "pubmedqa"]
    all_trials: List[Trial] = []
    manifest = {"datasets": {}, "seed": args.seed}
    for name in datasets:
        limit = args.limit or MINIMUM_SAMPLE_COUNTS.get(name, 0)
        target = out_dir / f"{name}.jsonl"
        if args.resume and target.exists():
            trials = read_jsonl(target)
        else:
            trials = fetch_public_trials(name, limit=limit, seed=args.seed)
            write_jsonl(target, trials)
        all_trials.extend(trials)
        manifest["datasets"][name] = {
            "rows": len(trials),
            "source": PUBLIC_DATASETS[name],
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.harmful_out or args.harmful_limit:
        target = Path(args.harmful_out) if args.harmful_out else out_dir / "harmful_retrieval.jsonl"
        if args.resume and target.exists():
            harmful = read_jsonl(target)
        else:
            harmful = construct_harmful_retrieval_set(all_trials, args.harmful_limit or 1500, args.seed)
            write_jsonl(target, harmful)
        manifest["datasets"]["harmful_retrieval"] = {
            "rows": len(harmful),
            "source": "constructed from public QA items with conflicting/irrelevant evidence",
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
