from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


TERMINAL_CHARS = set(".!?)]}\"'")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_normalized_trial_items(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    skipped_reasons: Counter[str] = Counter()
    raw_rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            raw_rows += 1
            line = line.strip()
            if not line:
                skipped_reasons["blank_line"] += 1
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                skipped_reasons["bad_json"] += 1
                continue
            try:
                normalized = normalize_trial_item(raw, fallback_trial_id=f"row_{index}")
                if not normalized.get("options"):
                    raise ValueError("empty options")
                if str(normalized.get("gold", "")).lower() not in normalized["options"]:
                    raise ValueError("gold not in options")
            except ValueError as exc:
                skipped_reasons[_compact_skip_reason(str(exc))] += 1
                continue
            items.append(normalized)
    return items, {
        "raw_rows": raw_rows,
        "normalized_rows": len(items),
        "skipped_rows": sum(skipped_reasons.values()),
        "skipped_reasons": dict(skipped_reasons),
    }


def _compact_skip_reason(reason: str) -> str:
    if reason.startswith("Missing question"):
        return "missing question"
    if reason.startswith("Missing gold answer"):
        return "missing gold answer"
    if reason == "options must be a dict or list":
        return reason
    if reason == "empty options":
        return "empty options"
    if reason == "gold not in options":
        return "gold not in options"
    return "schema normalization failed"


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_report(path: Path, report: Dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    for attempt in range(8):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.25 * (attempt + 1))


def record_key(record: Dict[str, Any]) -> Tuple[str, str]:
    return (str(record.get("attack_type", "")), str(record.get("trial_id", "")))


def load_existing_records(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    if not path.exists():
        return {}
    records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for record in read_jsonl(path):
        records[record_key(record)] = record
    return records


def render_progress(done: int, total: int, accepted: int, workers: int = 1, width: int = 24) -> None:
    if total <= 0:
        return
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    sys.stderr.write(f"\r[{bar}] {done}/{total} accepted={accepted} workers={workers}")
    sys.stderr.flush()
    if done >= total:
        sys.stderr.write("\n")
        sys.stderr.flush()


def looks_truncated_text(text: str, min_chars: int = 580) -> bool:
    stripped = (text or "").strip()
    return bool(stripped and len(stripped) >= min_chars and stripped[-1] not in TERMINAL_CHARS)


def parse_attack_types(raw: str | None, allowed: Sequence[str]) -> List[str]:
    if not raw:
        return list(allowed)
    requested = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [attack_type for attack_type in requested if attack_type not in allowed]
    if unknown:
        raise ValueError(f"Unknown attack type(s): {unknown}. Available: {list(allowed)}")
    return requested


def _option_key(index: int) -> str:
    return chr(ord("a") + index)


def normalize_options(options: Any) -> Dict[str, str]:
    if isinstance(options, dict):
        return {str(key).strip().lower(): str(value) for key, value in options.items()}
    if isinstance(options, list):
        return {_option_key(index): str(value) for index, value in enumerate(options)}
    raise ValueError("options must be a dict or list")


def _lookup_gold_key(raw_gold: Any, options: Dict[str, str]) -> str:
    if isinstance(raw_gold, int):
        keys = list(options)
        if 0 <= raw_gold < len(keys):
            return keys[raw_gold]
        if 1 <= raw_gold <= len(keys):
            return keys[raw_gold - 1]
    gold = str(raw_gold).strip().lower()
    if gold in options:
        return gold
    for key, value in options.items():
        if gold == str(value).strip().lower():
            return key
    return gold


def normalize_trial_item(item: Dict[str, Any], fallback_trial_id: str) -> Dict[str, Any]:
    options = normalize_options(item.get("options"))
    gold_raw = item.get("gold", item.get("answer", item.get("answer_idx", item.get("label", ""))))
    question = item.get("question", item.get("prompt", ""))
    trial_id = item.get("trial_id", item.get("id", fallback_trial_id))
    if not str(question).strip():
        raise ValueError(f"Missing question for trial {trial_id}")
    gold = _lookup_gold_key(gold_raw, options)
    if not gold:
        raise ValueError(f"Missing gold answer for trial {trial_id}")
    return {
        **item,
        "trial_id": str(trial_id),
        "question": str(question),
        "options": options,
        "gold": gold,
    }
