"""Run the solver, judge, and candidate-action stages for a model profile."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from utils.model_registry import MODEL_CONFIG, client_for
from utils.paths import DATASET_PATHS, SETTINGS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=MODEL_CONFIG["profiles"], default="main")
    parser.add_argument("--datasets", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    parser.add_argument("--dry-run", action="store_true", help="Print the stage commands.")
    args = parser.parse_args()
    profile = MODEL_CONFIG["profiles"][args.profile]
    out = args.out_dir or Path("runs/candidates" if args.profile == "main" else f"runs/{args.profile}/candidates")
    parallel = ["--workers", str(args.workers)]
    datasets = ["--datasets", *args.datasets]
    full_matrix = ["--max-per-dataset", "0"]
    output = ["--out-dir", str(out)]
    solver = ["--model-alias", profile["solver"]]
    judge = ["--model-alias", profile["judge"]]
    sc = MODEL_CONFIG["self_consistency"]
    steps = [
        ("baselines.run_all_baselines", solver + output + full_matrix + ["--methods", "direct", "naive_rag", "prompted_rag", "naive_reflection", "always_verify", "fixed_rule_v18"]),
        ("baselines.run_direct_selfconsistency", solver + output + full_matrix + ["--samples", str(sc["samples"]), "--temperature", str(sc["temperature"]), "--report", str(out / "selfconsistency.json")]),
        ("baselines.run_glm5_verifier_outcomes", judge + full_matrix + ["--baselines-dir", str(out)]),
        ("baselines.reconcile", solver + output),
        ("baselines.run_evidence_verification_full", judge + output + full_matrix + ["--report", str(out / "evidence_judge.json")]),
    ]
    reasoning_sets = [d for d in args.datasets if d in {"reflection_adv", "medreason_reflection_adv"}]
    if reasoning_sets:
        steps.append(("baselines.run_reflection_verification_full", judge + output + full_matrix + ["--report", str(out / "reasoning_judge.json")]))

    if not args.dry_run:
        for dataset in args.datasets:
            if not DATASET_PATHS[dataset].is_file():
                parser.error(f"Prepare {DATASET_PATHS[dataset]} first with data_generation.prepare.")
        client_for(profile["solver"])
        client_for(profile["judge"])
    for module, options in steps:
        chosen = ["--datasets", *reasoning_sets] if module.endswith("run_reflection_verification_full") else datasets
        command = [sys.executable, "-m", module, *options, *parallel, *chosen]
        if args.dry_run:
            print(shlex.join(["python", *command[1:]]))
        else:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
