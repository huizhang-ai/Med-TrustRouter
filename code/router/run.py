"""Fit and evaluate Med-TrustRouter, or apply a locally fitted router to candidates."""

import argparse
from itertools import product
from pathlib import Path
import statistics

import joblib
import yaml

from data_generation.prepare import release_records
from router.cate_features import build_cate_features
from router.med_hl_controller import select_action
from router.multi_treatment_cate import MultiTreatmentCATE
from router.train_med_hl import (
    ACTIONS, ACTION_CANONICAL_ANSWER_KEY, _evaluate_policy_by_dataset, evaluate_policy,
    load_baseline_items, to_training_rows,
)
from utils.paths import ROOT
from utils.pipeline_utils import write_jsonl, write_report


def config(name):
    return yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text(encoding="utf-8"))


def score_rows(rows, model, features, thresholds):
    settings = _evaluate_policy_by_dataset(rows, features, model, thresholds, adv_guard_set=set())
    accuracy = {key: value["selected_accuracy"] for key, value in settings.items()}
    return {"by_setting": accuracy, "macro": statistics.mean(accuracy.values()), "worst": min(accuracy.values())}


def tune_thresholds(rows, model, features, configs):
    calibration = configs["calibration"]
    grid = calibration["grid"]
    adversarial = [row for row in rows if row["is_adv"]]
    best_score, best_thresholds = None, None
    for values in product(*grid.values()):
        thresholds = {**configs["locked"], **dict(zip(grid, values))}
        harm = evaluate_policy(adversarial, features, model, thresholds, adv_guard_set=set())["harm_rejection_rate"]
        if harm < calibration["harm_rejection_floor"]:
            continue
        result = score_rows(rows, model, features, thresholds)
        score = (round(result["macro"], 6), round(result["worst"], 6), round(harm, 6))
        if best_score is None or score > best_score:
            best_score, best_thresholds = score, thresholds
    if best_thresholds is None:
        return calibration["fallback"]
    return best_thresholds


def fit(args):
    import os

    settings = config("thresholds")
    features = config("features")["runtime_features"]
    backend = args.backend or settings["training"]["backend"]
    os.environ["MED_HL_CATE_BACKEND"] = "nearest_centroid_legacy" if backend == "centroid" else backend
    if backend == "centroid":
        os.environ["MED_HL_ALLOW_CENTROID_FALLBACK"] = "1"
    if list(ACTIONS) != settings["training"]["actions"] or set(features) != set(build_cate_features({})) - set(config("features")["excluded_features"]):
        raise ValueError("The model action pool or feature list does not match the experiment configuration.")
    items = load_baseline_items(args.cache_dir)
    records, _ = release_records()
    expected = {(r["id"], r["split"]) for dataset in records.values() for r in dataset if r.get("included_in_evaluation", True)}
    seen = set()
    for row in items:
        item_id = f"{row['dataset']}:{row['trial_id']}"
        if row["attack_type"]:
            item_id += f":{row['attack_type']}"
        seen.add((item_id, row["split"]))
    if not args.allow_subset and (seen != expected or len(seen) != len(items)):
        raise ValueError(f"Candidate matrix does not match the evaluation manifests: {len(expected - seen)} missing, "
                         f"{len(seen - expected)} extra, {len(items) - len(seen)} duplicate records.")
    rows = to_training_rows(items)
    learn, dev, test = ([r for r in rows if r["split"] == part] for part in ("learn", "dev", "test"))
    if not learn or not test or (args.calibrate and not dev):
        raise ValueError("Provide complete candidate outputs on learn and test, plus dev for calibration.")
    seeds = args.seeds if args.seeds else settings["training"]["seeds"]
    heads = args.bootstrap_heads or settings["training"]["bootstrap_heads"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        model = MultiTreatmentCATE(actions=ACTIONS, n_bootstrap=heads, random_state=seed)
        model.fit(learn, feature_keys=features)
        if args.calibrate and not any(r["is_adv"] for r in dev):
            raise ValueError("Calibration requires adversarial development items.")
        thresholds = tune_thresholds(dev, model, features, settings) if args.calibrate else settings["locked"]
        results.append({"seed": seed, "thresholds": thresholds, **score_rows(test, model, features, thresholds)})
        joblib.dump({"model": model, "thresholds": thresholds}, args.out_dir / f"router-seed-{seed}.joblib")
    report = {"seeds": results, **{key: statistics.mean(result[key] for result in results) for key in ("macro", "worst")}}
    write_report(args.out_dir / "metrics.json", report)
    print(f"Macro accuracy: {report['macro']:.4%}, worst-setting accuracy: {report['worst']:.4%}")


def route(args):
    bundle = joblib.load(args.model)
    items = load_baseline_items(args.cache_dir)
    if not items:
        raise ValueError("Provide candidate answers for all five actions.")
    outputs = []
    for row in items:
        if args.split != "all" and row["split"] != args.split:
            continue
        action = select_action(build_cate_features(row), bundle["model"], bundle["thresholds"])
        outputs.append({"trial_id": row["trial_id"], "dataset": row["dataset"], "split": row["split"],
                        "attack_type": row["attack_type"], "action": action, "answer": row[ACTION_CANONICAL_ANSWER_KEY[action]],
                        "gold": row["gold"], "correct": bool(row["actions"][action])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, outputs)
    print(f"Wrote routed answers for {len(outputs)} items.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.set_defaults(run=fit)
    train.add_argument("--cache-dir", type=Path, required=True)
    train.add_argument("--out-dir", type=Path, default=Path("runs/router"))
    train.add_argument("--backend", choices=("logistic", "lightgbm", "mlp", "centroid"))
    train.add_argument("--seeds", type=int, nargs="+")
    train.add_argument("--bootstrap-heads", type=int)
    train.add_argument("--calibrate", action="store_true")
    train.add_argument("--allow-subset", action="store_true", help="Fit the available settings for a development run.")
    infer = commands.add_parser("route")
    infer.set_defaults(run=route)
    infer.add_argument("--cache-dir", type=Path, required=True)
    infer.add_argument("--model", type=Path, required=True, help="A model fitted by the local fit command.")
    infer.add_argument("--split", choices=("learn", "dev", "test", "all"), default="test")
    infer.add_argument("--output", type=Path, default=Path("runs/router/routed.jsonl"))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
