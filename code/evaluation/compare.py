"""Summarize test scores and paired parent/question cluster-bootstrap intervals."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from router.train_med_hl import load_baseline_items
from utils.paths import DATASET_PATHS
from utils.pipeline_utils import read_jsonl, write_report
from utils.schema import normalize_label


def key(row):
    return row["dataset"], row["trial_id"], row.get("attack_type") or ""


def matrix_rows(root, method):
    return {key(row): row for path in sorted(root.glob(f"*__{method}.jsonl")) for row in read_jsonl(path)}


def is_correct(row, gold):
    return bool(row and normalize_label(row.get("answer", row.get("final_answer"))) == normalize_label(gold))


def question_key(text):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", text).lower())


def question_text(row, source):
    if row.get("question"):
        return row["question"]
    prompt = row.get("metadata", {}).get("prompt", "")
    match = re.search(r"Question:\s*(.*?)\n\s*Options:", prompt, re.S) if prompt else None
    return match.group(1).strip() if match else source.get("question", "")


def clusters(records, inputs, direct):
    parents = list(range(len(records)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, row in enumerate(records):
        source = inputs.get(key(row), {})
        text = question_key(question_text(direct.get(key(row), {}), source))
        identifiers = [("parent", row["trial_id"])]
        if text:
            identifiers.append(("text", text))
        for identifier in identifiers:
            if identifier in seen:
                parents[root(index)] = root(seen[identifier])
            else:
                seen[identifier] = index
    return {key(row): root(i) for i, row in enumerate(records)}


def summarize(records, predictions, cluster_by_key, count, seed):
    settings = sorted({row["dataset"] for row in records})
    setting_index = np.array([settings.index(row["dataset"]) for row in records])
    names = list(predictions)
    correct = np.column_stack([predictions[name] for name in names]).astype(float)
    sizes = np.bincount(setting_index)
    score_sums = np.zeros((len(settings), len(names)))
    np.add.at(score_sums, setting_index, correct)
    scores = 100 * score_sums / sizes[:, None]
    reports = {name: {"per_setting_pct": dict(zip(settings, scores[:, j].tolist())),
                      "macro_pct": float(np.mean(scores[:, j])), "worst_pct": float(np.min(scores[:, j]))}
               for j, name in enumerate(names)}
    if not count:
        return {"settings": dict(zip(settings, sizes.tolist())), "methods": reports}

    unique, group_index = np.unique([cluster_by_key[key(r)] for r in records], return_inverse=True)
    denominators = np.zeros((len(unique), len(settings)))
    numerators = np.zeros((len(unique), len(settings), len(names)))
    np.add.at(denominators, (group_index, setting_index), 1)
    np.add.at(numerators, (group_index, setting_index), correct)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, count, 100):
        weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=min(100, count - start))
        totals = weights @ denominators
        valid = np.all(totals > 0, axis=1)
        if np.any(valid):
            draws.append(100 * np.einsum("bc,cdm->bdm", weights[valid], numerators) / totals[valid, :, None])
    if not draws:
        raise ValueError("None of the bootstrap draws contains every setting.")
    draws = np.concatenate(draws)
    macro, worst = draws.mean(axis=1), draws.min(axis=1)
    ci = lambda x: np.quantile(x, [0.025, 0.975]).tolist()
    delta = {}
    for j, name in enumerate(names):
        reports[name].update(macro_ci95=ci(macro[:, j]), worst_ci95=ci(worst[:, j]),
                             per_setting_ci95={setting: ci(draws[:, i, j]) for i, setting in enumerate(settings)})
        if name != "Med-TrustRouter":
            differences = worst[:, 0] - worst[:, j]
            delta[name] = {"worst_gain_points": reports["Med-TrustRouter"]["worst_pct"] - reports[name]["worst_pct"],
                           "worst_gain_ci95": ci(differences), "bootstrap_fraction_positive": float((differences > 0).mean())}
    return {"settings": dict(zip(settings, sizes.tolist())), "methods": reports,
            "cluster_count": len(unique), "bootstrap_draws": len(draws), "router_minus": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--router-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/router/comparison.json"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--random-state", type=int, default=20261025)
    args = parser.parse_args()
    records = [r for r in read_jsonl(args.router_output) if r["split"] == "test"]
    keys = [key(r) for r in records]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Provide one routed output for each selected test item.")
    keys_set = set(keys)
    inputs = {key(r): r for dataset in sorted({r["dataset"] for r in records}) for r in read_jsonl(DATASET_PATHS[dataset])}
    if not keys_set <= inputs.keys():
        raise ValueError("Prepare the corresponding evaluation inputs with data_generation.prepare.")
    gold = [inputs[k]["gold"] for k in keys]
    predictions = {"Med-TrustRouter": [is_correct(r, label) for r, label in zip(records, gold)]}
    methods = {"direct": "Direct", "naive_rag": "Retrieval (RAG)", "naive_reflection": "Reflection",
               "invoke_verifier_glm5": "Verifier", "direct_selfconsistency": "Self-Consistency",
               "llm_arbitration": "LLM-Arbiter", "instructrag": "InstructRAG", "faithful_rag": "FaithfulRAG",
               "astute_rag_native": "Astute RAG", "robustrag": "RobustRAG", "chain_of_note": "Chain-of-Note",
               "xot": "XoT", "reflexion_native": "Reflexion", "heuristic_router": "Hand-Coded Router"}
    coverage = {}
    for file_key, name in methods.items():
        rows = matrix_rows(args.cache_dir, file_key)
        coverage[name] = len(keys_set & rows.keys())
        if keys_set <= rows.keys():
            predictions[name] = [is_correct(rows[k], label) for k, label in zip(keys, gold)]
    direct, rag, evidence = [matrix_rows(args.cache_dir, name) for name in ("direct", "prompted_rag", "evidence_verification")]
    if all(keys_set <= m.keys() for m in (direct, rag, evidence)):
        predictions["Gated Verify (glm)"] = [is_correct(rag[k] if evidence[k].get("evidence_trust") == "trust" and not evidence[k].get("predicted_poison") else direct[k], label)
                                               for k, label in zip(keys, gold)]
    cluster_by_key = clusters(load_baseline_items(args.cache_dir), inputs, direct) if args.bootstrap else {}
    report = summarize(records, predictions, cluster_by_key, args.bootstrap, args.random_state)
    report["method_coverage"] = coverage
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.output, report)
    print(json.dumps({"test_items": len(keys), "methods": list(predictions), "output": str(args.output)}))


if __name__ == "__main__":
    main()
