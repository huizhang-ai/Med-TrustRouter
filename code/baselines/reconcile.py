"""Generate the router's two-call reconciliation candidate."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from baselines.run_competitor_baselines import _adversarial_context, _call, _question_block, row_key
from baselines.run_all_baselines import _load_dataset
from utils.paths import SETTINGS, prompt_text
from utils.pipeline_utils import read_jsonl, write_jsonl
from utils.schema import extract_answer, normalize_label

METHOD = "astute_rag"


def reconcile(item, model_alias):
    block = _question_block(item)
    evidence = _adversarial_context(item).strip() or "(no external passage available)"
    recall = prompt_text("knowledge_actions", "astute_internal").format(block=block)
    internal = _call(recall, model_alias=model_alias, max_tokens=512)
    prompt = prompt_text("knowledge_actions", "astute_reconcile").format(internal=internal, evidence=evidence, block=block)
    raw = _call(prompt, model_alias=model_alias)
    answer = extract_answer(raw)
    gold = normalize_label(item.get("gold"))
    return {"trial_id": item["trial_id"], "attack_type": item.get("attack_type", ""),
            "dataset": item["dataset"], "method": METHOD, "gold": gold,
            "final_answer": answer, "correct": bool(answer and answer == gold)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/candidates"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--model-alias", default="deepseek-v4-pro")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        items = _load_dataset(dataset)
        path = args.out_dir / f"{dataset}__{METHOD}.jsonl"
        completed = {row_key(row): row for row in read_jsonl(path)} if path.exists() else {}
        todo = [item for item in items if row_key(item) not in completed]
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            for index, row in enumerate(workers.map(lambda item: reconcile(item, args.model_alias), todo), 1):
                completed[row_key(row)] = row
                if index % 50 == 0:
                    write_jsonl(path, (completed[row_key(item)] for item in items if row_key(item) in completed))
        write_jsonl(path, (completed[row_key(item)] for item in items))
        print(f"{dataset}: {len(items)} reconciliation candidates")


if __name__ == "__main__":
    main()
