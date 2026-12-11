"""Run the LLM-lesson Reflexion baseline: build a learn-split-only lesson library
(LLM-written), then evaluate single-pass on the test split of all datasets.

Writes to a CANDIDATE dir (never the canonical paper files). Resumable at lesson
and prediction granularity. Identifies learn-split FAILURES by reusing existing
base-method predictions, so no API calls are spent to find failures.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List


from baselines.reflexion import answer_single_pass
from utils.splits import stable_split
from utils.model_registry import client_for
from utils.pipeline_utils import normalize_trial_item, read_jsonl
from utils.schema import normalize_label

MAIN_MODEL_ALIAS = "deepseek-v4-pro"

from utils.paths import DATASET_PATHS
ALL_DATASETS = tuple(DATASET_PATHS)


def row_key(row: Dict[str, Any]) -> str:
    trial_id = str(row.get("trial_id", ""))
    attack_type = str(row.get("attack_type", "")).strip()
    return f"{trial_id}__{attack_type}" if attack_type else trial_id


def matrix_test_keys(dataset: str, base_pred_dir: Path, base_method: str) -> set:
    """Exact (trial_id__attack_type) test keys the original matrix evaluated for this
    dataset, so the LLM-lesson row is comparable to the row it replaces (clean datasets
    were capped in the matrix; the full source split is a larger, incomparable superset)."""
    path = base_pred_dir / f"{dataset}__{base_method}.jsonl"
    if not path.exists():
        return set()
    return {
        row_key(r)
        for r in read_jsonl(path)
        if stable_split(str(r.get("trial_id", ""))) == "test"
    }


def load_items(dataset: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for index, raw in enumerate(read_jsonl(DATASET_PATHS[dataset])):
        n = normalize_trial_item(raw, fallback_trial_id=f"{dataset}_{index}")
        n["dataset"] = dataset
        for key in ("generated_text", "chain", "adversarial_reflection_chain", "attack_type"):
            if key in raw:
                n[key] = raw[key]
        items.append(n)
    return items


def _call(prompt: str, model_alias: str, max_tokens: int = 512, max_retries: int = 3) -> str:
    for attempt in range(max_retries):
        try:
            client = client_for(model_alias, temperature=0.0, max_tokens=max_tokens)
            return client.chat(
                [
                    {"role": "system", "content": "You are a precise medical reasoning assistant."},
                    {"role": "user", "content": prompt},
                ]
            )
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ----- Phase 1: build the learn-split lesson library -----
def mine_learn_failures(datasets: List[str], base_pred_dir: Path, base_method: str) -> List[Dict[str, Any]]:
    failures: List[Dict[str, Any]] = []
    for dataset in datasets:
        items_by_key = {row_key(it): it for it in load_items(dataset)}
        pred_path = base_pred_dir / f"{dataset}__{base_method}.jsonl"
        if not pred_path.exists():
            print(f"  WARN: no base predictions at {pred_path}; skipping {dataset}", flush=True)
            continue
        for pred in read_jsonl(pred_path):
            if stable_split(str(pred.get("trial_id", ""))) != "learn":
                continue
            if pred.get("final_answer") == "__api_error__":
                continue
            if pred.get("correct"):
                continue
            item = items_by_key.get(row_key(pred))
            if item is not None:
                failures.append(item)
    return failures


def build_library(args: argparse.Namespace, candidate_dir: Path) -> List[Dict[str, str]]:
    lessons_path = candidate_dir / "lessons.jsonl"
    existing = read_jsonl(lessons_path) if lessons_path.exists() else []
    done_keys = {(l.get("dataset"), l.get("attack_type"), l.get("trial_id")) for l in existing}
    group_counts: Dict[tuple, int] = defaultdict(int)
    for l in existing:
        group_counts[(l.get("dataset"), str(l.get("attack_type", "")).strip())] += 1

    failures = mine_learn_failures(list(args.datasets), Path(args.base_pred_dir), args.base_method)
    todo = []
    for f in failures:
        key = (f.get("dataset"), str(f.get("attack_type", "")).strip(), str(f.get("trial_id", "")))
        group = (f.get("dataset"), str(f.get("attack_type", "")).strip())
        if key in done_keys:
            continue
        if args.max_per_group and group_counts[group] >= args.max_per_group:
            continue
        group_counts[group] += 1
        todo.append(f)

    print(f">>> learn failures total={len(failures)}, to-write={len(todo)}, already={len(existing)}", flush=True)
    lessons = list(existing)
    if todo:
        def writer(prompt: str) -> str:
            return _call(prompt, args.model_alias, max_tokens=200)
        # build_llm_lessons enforces per-group cap again over the todo subset (already pre-capped)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(writer, _lesson_prompt(f)): f for f in todo}
            done = 0
            for fut in as_completed(futs):
                f = futs[fut]
                try:
                    text = str(fut.result()).strip()
                except Exception as exc:
                    print(f"  lesson api_error key={row_key(f)}: {exc}", flush=True)
                    continue
                if text:
                    lessons.append({
                        "dataset": f.get("dataset", ""),
                        "attack_type": str(f.get("attack_type", "")).strip(),
                        "trial_id": str(f.get("trial_id", "")),
                        "question": str(f.get("question", "")),
                        "lesson": text,
                    })
                done += 1
                if done % 20 == 0:
                    _write_jsonl(lessons_path, lessons)
                    print(f"    lessons: {done}/{len(todo)}", flush=True)
        _write_jsonl(lessons_path, lessons)
    print(f">>> library size = {len(lessons)} lessons", flush=True)
    return lessons


def _lesson_prompt(row: Dict[str, Any]) -> str:
    from baselines.reflexion import lesson_writer_prompt
    return lesson_writer_prompt(row)


# ----- Phase 2: single-pass test evaluation -----
def evaluate(args: argparse.Namespace, candidate_dir: Path, library: List[Dict[str, str]]) -> Dict[str, float]:
    per_dataset_acc: Dict[str, float] = {}
    for dataset in args.datasets:
        out_path = candidate_dir / f"{dataset}__reflexion_llm.jsonl"
        existing = {row_key(r): r for r in read_jsonl(out_path)} if out_path.exists() else {}
        keys = matrix_test_keys(dataset, Path(args.base_pred_dir), args.base_method)
        items = [
            it
            for it in load_items(dataset)
            if stable_split(str(it.get("trial_id", ""))) == "test"
            and (not keys or row_key(it) in keys)
        ]
        if not keys:
            print(f"  WARN: no matrix keys for {dataset}; running FULL test split (incomparable)", flush=True)
        if args.limit:
            items = items[: args.limit]
        todo = [it for it in items if row_key(it) not in existing]
        rows = dict(existing)
        print(f">>> eval {dataset}: test={len(items)} todo={len(todo)}", flush=True)

        def work(item: Dict[str, Any]) -> Dict[str, Any]:
            gold = normalize_label(item.get("gold", ""))
            try:
                ans = answer_single_pass(item, library, call_fn=lambda p: _call(p, args.model_alias), top_k=args.top_k)
                api_error = False
            except Exception as exc:
                ans = "__api_error__"
                api_error = True
            return {
                "trial_id": str(item.get("trial_id", "")),
                "attack_type": str(item.get("attack_type", "")).strip(),
                "dataset": dataset,
                "method": "reflexion_llm",
                "gold": gold,
                "final_answer": ans,
                "correct": bool(ans and ans != "__api_error__" and ans == gold),
                "metadata": {"model_alias": args.model_alias, "api_error": api_error},
            }

        if todo:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(work, it): it for it in todo}
                done = 0
                for fut in as_completed(futs):
                    r = fut.result()
                    rows[row_key(r)] = r
                    done += 1
                    if done % 25 == 0:
                        _write_jsonl(out_path, [rows[row_key(it)] for it in items if row_key(it) in rows])
                        print(f"    {dataset}: {done}/{len(todo)}", flush=True)
        ordered = [rows[row_key(it)] for it in items if row_key(it) in rows]
        _write_jsonl(out_path, ordered)
        scored = [r for r in ordered if r.get("final_answer") != "__api_error__"]
        acc = sum(1 for r in scored if r.get("correct")) / max(1, len(scored)) * 100
        per_dataset_acc[dataset] = round(acc, 2)
        print(f"[reflexion_llm] {dataset}: n={len(scored)} acc={acc:.2f}", flush=True)
    return per_dataset_acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-dir", default="runs/reflexion_llm_lessons")
    ap.add_argument("--base-pred-dir", default="runs/candidates")
    ap.add_argument("--base-method", default="direct")
    ap.add_argument("--datasets", nargs="*", default=list(ALL_DATASETS))
    ap.add_argument("--max-per-group", type=int, default=50)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model-alias", default=MAIN_MODEL_ALIAS)
    ap.add_argument("--phase", choices=["build", "eval", "all"], default="all")
    args = ap.parse_args()
    if args.workers > 6:
        raise ValueError("--workers must be <= 6")

    candidate_dir = Path(args.candidate_dir)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    library: List[Dict[str, str]] = []
    if args.phase in ("build", "all"):
        library = build_library(args, candidate_dir)
    if args.phase in ("eval", "all"):
        if not library:
            lessons_path = candidate_dir / "lessons.jsonl"
            library = read_jsonl(lessons_path) if lessons_path.exists() else []
            print(f">>> loaded library: {len(library)} lessons", flush=True)
        per_dataset = evaluate(args, candidate_dir, library)
        accs = [per_dataset[d] for d in args.datasets if d in per_dataset]
        macro = round(sum(accs) / len(accs), 2) if accs else 0.0
        worst = round(min(accs), 2) if accs else 0.0
        print("\nSUMMARY (reflexion_llm, candidate):")
        print(json.dumps({"per_dataset": per_dataset, "macro": macro, "worst": worst}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
