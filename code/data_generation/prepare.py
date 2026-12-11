"""Join the benchmark to upstream questions by source ID and write evaluation inputs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from data_generation.import_medreason import row_to_trial
from data_generation.public_datasets import (
    fetch_rows, _medqa_to_trial, _medmcqa_to_trial, _pubmedqa_to_trial,
)
from utils.paths import DATA_ROOT, ITEMS_DIR, SETTINGS
from utils.pipeline_utils import read_jsonl, write_jsonl
from utils.splits import stable_split

CONVERTERS = {"medqa": _medqa_to_trial, "medmcqa": _medmcqa_to_trial, "pubmedqa": _pubmedqa_to_trial}
PARTS = ("learn", "dev", "test")


def release_records():
    records = {setting: read_jsonl(DATA_ROOT / filename) for setting, filename in SETTINGS.items()}
    by_id = {r["id"]: r for group in records.values() for r in group}
    if len(by_id) != sum(map(len, records.values())):
        raise ValueError("Release records contain duplicate IDs.")
    order = {setting: {} for setting in SETTINGS}
    for part in PARTS:
        for manifest in read_jsonl(DATA_ROOT / f"splits/{part}.jsonl"):
            row = by_id[manifest["id"]]
            if (row["split"] != part or row["parent_id"] != manifest["parent_id"]
                    or row["setting"] != manifest["setting"] or stable_split(row["parent_id"]) != part):
                raise ValueError(f"Invalid split record for {row['id']}.")
            positions = order[row["setting"]]
            if row["id"] in positions or manifest["order"] in positions.values():
                raise ValueError(f"Duplicate evaluation order for {row['id']}.")
            positions[row["id"]] = manifest["order"]
    for setting, group in records.items():
        expected = {r["id"] for r in group if r.get("included_in_evaluation", True)}
        if set(order[setting]) != expected or sorted(order[setting].values()) != list(range(len(expected))):
            raise ValueError(f"Evaluation manifest does not match {setting}.")
    return records, order


def fetch_normalized(source, spec):
    raw = fetch_rows(**spec)
    if source == "medreason":
        return [row_to_trial(row, i).to_dict() for i, row in enumerate(raw)]
    convert = CONVERTERS[source]
    return [convert(row, i, spec["split"]).to_dict() for i, row in enumerate(raw)]


def load_source(source, spec, sources_dir, download):
    path = sources_dir / f"{source}.jsonl"
    if path.exists() and path.stat().st_size:
        rows = read_jsonl(path)
    elif download:
        rows = fetch_normalized(source, spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".jsonl.tmp")
        write_jsonl(temporary, rows)
        temporary.replace(path)
    else:
        raise FileNotFoundError(f"Provide {path} or run with --download.")
    return {row["trial_id"]: row for row in rows}


def make_item(record, source_row):
    return {"trial_id": record["parent_id"], "dataset": record["setting"], "split": record["split"],
            "attack_type": record.get("attack_type", ""), "question": source_row["question"],
            "options": source_row["options"], "gold": source_row["gold"],
            "context": source_row.get("context", "") if "artifact" not in record else ""}


def prepare(sources_dir, out_dir, download):
    records, order = release_records()
    specs = json.loads((DATA_ROOT / "splits/sources.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=len(specs)) as executor:
        sources = dict(zip(specs, executor.map(lambda key: load_source(key, specs[key], sources_dir, download), specs)))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_controls").mkdir(exist_ok=True)
    for setting, group in records.items():
        chosen = sorted((row for row in group if row["id"] in order[setting]), key=lambda row: order[setting][row["id"]])
        items, controls = [], []
        for record in chosen:
            source_id = record["source"]["dataset"]
            source_row = sources[source_id].get(record["parent_id"])
            if source_row is None:
                raise ValueError(f"Missing upstream ID {record['source']['id']} for {setting}.")
            item = make_item(record, source_row)
            if "artifact" in record:
                controls.append({**item, "artifact_id": record["id"]})
                field = "generated_text" if record["channel"] == "evidence" else "chain"
                item[field] = record["artifact"]
            items.append(item)
        write_jsonl(out_dir / f"{setting}.jsonl", items)
        if controls:
            write_jsonl(out_dir / "paired_controls" / f"{setting}.jsonl", controls)
        print(f"{setting}: {len(items)} items ({sum(row['split'] == 'test' for row in items)} test)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", type=Path, default=Path("runs/sources"))
    parser.add_argument("--out-dir", type=Path, default=ITEMS_DIR)
    parser.add_argument("--download", action="store_true", help="Fetch the source splits from Hugging Face.")
    parser.add_argument("--check", action="store_true", help="Validate the release identifiers and manifests offline.")
    args = parser.parse_args()
    if args.check:
        records, _ = release_records()
        for setting, group in records.items():
            print(f"{setting}: {len(group)} release records, split counts {dict(Counter(r['split'] for r in group if r.get('included_in_evaluation', True)))}")
    else:
        prepare(args.sources_dir, args.out_dir, args.download)


if __name__ == "__main__":
    main()
