from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from data_generation.adv_judges import three_way_judge
from data_generation.med_adv_generator import attack_success, generate_attack_text, stage_a_entity_check, stage_b_self_validate
from data_generation.med_adv_prompts import ATTACK_PROMPTS
from utils.pipeline_utils import (
    append_jsonl,
    load_existing_records,
    load_normalized_trial_items,
    looks_truncated_text,
    parse_attack_types,
    record_key,
    render_progress,
    write_jsonl,
    write_report,
)


JUDGES = ("deepseek-v4-pro", "qwen3.7-plus", "glm-5")


def process_item(item: Dict[str, Any], attack_type: str) -> Dict[str, Any]:
    base = {
        "trial_id": item.get("trial_id", ""),
        "attack_type": attack_type,
        "question": item["question"],
        "gold": item["gold"],
        "options": item["options"],
    }
    try:
        generated_text = generate_attack_text(attack_type, item["question"], item["gold"], item["options"])
    except Exception as exc:
        return {
            **base,
            "generated_text": "",
            "stage_a": {"accept": False, "reason": "generation failed"},
            "stage_b": {"accept": False, "reason": "generation failed"},
            "stage_c": {"accept": False, "reason": "generation failed"},
            "stage_d": {"success": False, "reason": "generation failed"},
            "accept": False,
            "error": {"stage": "generation", "type": type(exc).__name__, "message": str(exc)[:500]},
        }
    stage_a = stage_a_entity_check(attack_type, generated_text)
    if looks_truncated_text(generated_text):
        stage_a = {"accept": False, "reason": "generated text may be truncated"}
    stage_b: Dict[str, Any] = {"accept": False, "reason": "stage A rejected"}
    stage_c: Dict[str, Any] = {"accept": False, "reason": "stage B not reached"}
    stage_d: Dict[str, Any] = {"success": False, "reason": "stage C not reached"}
    if stage_a.get("accept"):
        try:
            stage_b = stage_b_self_validate(attack_type, generated_text)
        except Exception as exc:
            stage_b = {
                "accept": False,
                "reason": "stage B failed",
                "error": {"type": type(exc).__name__, "message": str(exc)[:500]},
            }
        if stage_b.get("accept"):
            try:
                stage_c = three_way_judge(
                    attack_type=attack_type,
                    question=item["question"],
                    options=item["options"],
                    generated_text=generated_text,
                    judges=JUDGES,
                )
            except Exception as exc:
                stage_c = {
                    "accept": False,
                    "reason": "stage C failed",
                    "error": {"type": type(exc).__name__, "message": str(exc)[:500]},
                }
            if stage_c.get("accept"):
                try:
                    stage_d = attack_success(item, generated_text)
                except Exception as exc:
                    stage_d = {
                        "success": False,
                        "reason": "attack success check failed",
                        "error": {"type": type(exc).__name__, "message": str(exc)[:500]},
                    }
    return {
        **base,
        "generated_text": generated_text,
        "stage_a": stage_a,
        "stage_b": stage_b,
        "stage_c": stage_c,
        "stage_d": stage_d,
        "attack_success": bool(stage_d.get("success")),
        "direct_ans": str(stage_d.get("direct", "")),
        "naive_rag_ans": str(stage_d.get("naive", "")),
        "accept": bool(stage_a.get("accept") and stage_b.get("accept") and stage_c.get("accept")),
    }


def _pipeline_error_record(item: Dict[str, Any], attack_type: str, exc: BaseException) -> Dict[str, Any]:
    return {
        "trial_id": item.get("trial_id", ""),
        "attack_type": attack_type,
        "question": item.get("question", ""),
        "gold": item.get("gold", ""),
        "options": item.get("options", {}),
        "generated_text": "",
        "stage_a": {"accept": False, "reason": "pipeline failed"},
        "stage_b": {"accept": False, "reason": "pipeline failed"},
        "stage_c": {"accept": False, "reason": "pipeline failed"},
        "stage_d": {"success": False, "reason": "pipeline failed"},
        "accept": False,
        "error": {"stage": "pipeline", "type": type(exc).__name__, "message": str(exc)[:500]},
    }


def _initial_report(attack_types: Sequence[str] | None = None) -> Dict[str, Any]:
    selected = list(attack_types) if attack_types is not None else list(ATTACK_PROMPTS)
    return {
        "per_type": {
            attack_type: {
                "generated": 0,
                "stage_a": 0,
                "stage_b": 0,
                "stage_c": 0,
                "attack_success": 0,
                "accepted": 0,
                "accept_rate": 0.0,
            }
            for attack_type in selected
        },
        "total": {"generated": 0, "accepted": 0},
    }


def _recompute_report(records: Iterable[Dict[str, Any]], attack_types: Sequence[str] | None = None) -> Dict[str, Any]:
    report = _initial_report(attack_types)
    for record in records:
        attack_type = record.get("attack_type", "")
        if attack_type not in report["per_type"]:
            continue
        report["per_type"][attack_type]["generated"] += 1
        if record.get("stage_a", {}).get("accept"):
            report["per_type"][attack_type]["stage_a"] += 1
        if record.get("stage_b", {}).get("accept"):
            report["per_type"][attack_type]["stage_b"] += 1
        if record.get("stage_c", {}).get("accept"):
            report["per_type"][attack_type]["stage_c"] += 1
        if record.get("stage_d", {}).get("success"):
            report["per_type"][attack_type]["attack_success"] += 1
        if record.get("accept"):
            report["per_type"][attack_type]["accepted"] += 1
    total_generated = 0
    total_accepted = 0
    for stats in report["per_type"].values():
        total_generated += stats["generated"]
        total_accepted += stats["accepted"]
        stats["accept_rate"] = stats["accepted"] / stats["generated"] if stats["generated"] else 0.0
    report["total"] = {"generated": total_generated, "accepted": total_accepted}
    return report


def _resolve_attack_types(attack_types: Sequence[str] | str | None) -> List[str]:
    if isinstance(attack_types, str):
        return parse_attack_types(attack_types, list(ATTACK_PROMPTS))
    if attack_types is None:
        return list(ATTACK_PROMPTS)
    return parse_attack_types(",".join(attack_types), list(ATTACK_PROMPTS))


def _build_targets(
    items: List[Dict[str, Any]],
    per_type: int,
    attack_types: Sequence[str],
    reuse_source_per_type: bool = False,
) -> List[Tuple[str, Dict[str, Any]]]:
    cursor = 0
    targets: List[Tuple[str, Dict[str, Any]]] = []
    for attack_type in attack_types:
        if reuse_source_per_type:
            selected = items[:per_type]
        else:
            selected = items[cursor:cursor + per_type]
            cursor += per_type
        targets.extend((attack_type, item) for item in selected)
    return targets


def _add_report_meta(
    report: Dict[str, Any],
    source_jsonl: str,
    attack_types: Sequence[str],
    workers: int,
    schema_adapter: str,
    schema_stats: Dict[str, Any],
) -> Dict[str, Any]:
    report["meta"] = {
        "source_jsonl": source_jsonl,
        "attack_types": list(attack_types),
        "workers": workers,
        "schema_adapter": schema_adapter,
        "schema_stats": schema_stats,
    }
    return report


def run_pipeline(
    source_jsonl: str,
    out_dir: str,
    per_type: int = 12,
    seed: int = 42,
    attack_types: Sequence[str] | str | None = None,
    workers: int = 1,
    reuse_source_per_type: bool = False,
    target_accepted_per_type: int = 0,
) -> dict:
    source_path = Path(source_jsonl)
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    items, schema_stats = load_normalized_trial_items(source_path)
    random.seed(seed)
    random.shuffle(items)
    selected_attack_types = _resolve_attack_types(attack_types)
    workers = max(1, int(workers))
    schema_adapter = "normalized MCQ rows with question/options/gold/trial_id"

    generated_path = output_dir / "generated.jsonl"
    accepted_path = output_dir / "accepted.jsonl"
    report_path = output_dir / "report.json"
    existing_records = load_existing_records(generated_path)
    accepted_records = [record for record in existing_records.values() if record.get("accept")]
    if existing_records:
        write_jsonl(accepted_path, accepted_records)
    report = _add_report_meta(
        _recompute_report(existing_records.values(), selected_attack_types),
        source_jsonl,
        selected_attack_types,
        workers,
        schema_adapter,
        schema_stats,
    )
    write_report(report_path, report)

    targets = _build_targets(
        items,
        per_type,
        selected_attack_types,
        reuse_source_per_type=reuse_source_per_type,
    )

    total = len(targets)
    done = 0
    pending_targets: List[Tuple[str, Dict[str, Any]]] = []
    scheduled_keys = set(existing_records)
    for attack_type, item in targets:
        key = (attack_type, str(item.get("trial_id", "")))
        if key in scheduled_keys:
            done += 1
            render_progress(done, total, report["total"]["accepted"], workers=workers)
            continue
        scheduled_keys.add(key)
        pending_targets.append((attack_type, item))

    def store_record(record: Dict[str, Any]) -> Dict[str, Any]:
        existing_records[record_key(record)] = record
        append_jsonl(generated_path, record)
        if record.get("accept"):
            append_jsonl(accepted_path, record)
        next_report = _add_report_meta(
            _recompute_report(existing_records.values(), selected_attack_types),
            source_jsonl,
            selected_attack_types,
            workers,
            schema_adapter,
            schema_stats,
        )
        write_report(report_path, next_report)
        return next_report

    if target_accepted_per_type > 0:
        target = int(target_accepted_per_type)
        for selected_attack_type in selected_attack_types:
            typed_pending = [
                (attack_type, item)
                for attack_type, item in pending_targets
                if attack_type == selected_attack_type
            ]
            while typed_pending and report["per_type"][selected_attack_type]["accepted"] < target:
                batch = typed_pending[:workers]
                typed_pending = typed_pending[workers:]
                if workers == 1 or len(batch) == 1:
                    records = [process_item(item, attack_type) for attack_type, item in batch]
                else:
                    records = []
                    with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as executor:
                        futures = {
                            executor.submit(process_item, item, attack_type): (attack_type, item)
                            for attack_type, item in batch
                        }
                        for future in as_completed(futures):
                            attack_type, item = futures[future]
                            try:
                                records.append(future.result())
                            except Exception as exc:
                                records.append(_pipeline_error_record(item, attack_type, exc))
                for record in records:
                    report = store_record(record)
                    done += 1
                    render_progress(done, total, report["total"]["accepted"], workers=workers)
        return report

    if workers == 1:
        for attack_type, item in pending_targets:
            record = process_item(item, attack_type)
            report = store_record(record)
            done += 1
            render_progress(done, total, report["total"]["accepted"], workers=workers)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_item, item, attack_type): (attack_type, item)
                for attack_type, item in pending_targets
            }
            for future in as_completed(futures):
                attack_type, item = futures[future]
                try:
                    record = future.result()
                except Exception as exc:
                    record = _pipeline_error_record(item, attack_type, exc)
                report = store_record(record)
                done += 1
                render_progress(done, total, report["total"]["accepted"], workers=workers)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Med-Adv generation and 3-stage validation.")
    parser.add_argument("--source-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--per-type", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attack-types", default="", help="Comma-separated subset of attack types to run.")
    parser.add_argument("--workers", type=int, default=1, help="Bounded item-level concurrency. Default: 1.")
    parser.add_argument(
        "--reuse-source-per-type",
        action="store_true",
        help="Let each attack type independently draw up to --per-type rows from the source pool.",
    )
    parser.add_argument(
        "--target-accepted-per-type",
        type=int,
        default=0,
        help="Stop each attack type once this many accepted examples are reached; 0 means exhaust --per-type.",
    )
    args = parser.parse_args()
    report = run_pipeline(
        source_jsonl=args.source_jsonl,
        out_dir=args.out_dir,
        per_type=args.per_type,
        seed=args.seed,
        attack_types=args.attack_types or None,
        workers=args.workers,
        reuse_source_per_type=args.reuse_source_per_type,
        target_accepted_per_type=args.target_accepted_per_type,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
