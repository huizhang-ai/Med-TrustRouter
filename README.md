# Med-TrustRouter

Official implementation and benchmark for **Learning When to Trust Medical Knowledge: Regression-Safe Routing for Clinical Reasoning** by Hui Zhang, Yujia Zeng, and Yuhao Xin (AAAI-27). [Paper and technical appendix](https://arxiv.org/abs/2610.19663) ? [Hugging Face Dataset](https://huggingface.co/datasets/huihui1234/Med-TrustRouter-Benchmark).

Med-TrustRouter selects a candidate answer for each medical question. It estimates action correctness from runtime signals, including model agreement and the evidence judge's assessment. The router weighs predicted gains against uncertainty and can retain the direct answer or select an evidence-grounded candidate. The benchmark covers misleading retrieved evidence, misleading reasoning chains, and clean evaluation settings.

![Med-TrustRouter framework: candidate generation, runtime signals, action values, and calibrated selection](assets/med-trustrouter-overview.png)

| Directory | Contents |
| --- | --- |
| [`data/`](data/README.md) | Four synthetic poisoning sets, clean source references, and the evaluation splits |
| `code/` | Benchmark construction, candidate generation, baselines, routing, and evaluation |
| `prompts/` | Generation, filtering, knowledge-use, and judge templates |
| `configs/` | Model profiles, the 53 runtime features and 21 excluded features, and controller calibration |

## Install

Use 64-bit Python 3.12. Create a virtual environment, activate it, then run the commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=code
```

In PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and set `$env:PYTHONPATH = "code"`.

## Benchmark and evaluation

Browse or download the four synthetic benchmark sets, clean source references, and split manifests on [Hugging Face](https://huggingface.co/datasets/huihui1234/Med-TrustRouter-Benchmark).

Validate the manifests and prepare the evaluation inputs from the upstream datasets. `--download` uses the source dataset IDs in `data/splits/sources.json`. The prepared inputs and matching clean controls are written under `runs/items/`.

```bash
python -m data_generation.prepare --check
python -m data_generation.prepare --download
```

The main profile uses DeepSeek-V4-Pro and GLM-5. Set `DEEPSEEK_API_KEY` and `DASHSCOPE_API_KEY` in your environment. `configs/models.yaml` defines the main and transfer profiles. The main `--dry-run` command only prints the generation steps. When running the self-consistency script in dry-run mode separately, use a separate output directory and report path to keep gold-answer placeholders out of the evaluation cache.

```bash
python -m evaluation.generate_candidates --profile main --dry-run
python -m evaluation.generate_candidates --profile main
python -m router.run fit --cache-dir runs/candidates --out-dir runs/router
python -m router.run route --cache-dir runs/candidates --model runs/router/router-seed-0.joblib --output runs/router/routed.jsonl
```

The fit command trains 30 bootstrap heads per action across seeds 0–4 and evaluates the locked operating point. It writes per-setting, macro, and worst-setting accuracy to `runs/router/metrics.json`. To select thresholds on the development split, add `--calibrate`. Routing consumes the generated candidates and writes the selected action and answer for each test item. Use a model file produced by your own fit command.

Run the comparison methods and summarize the locally generated predictions.

```bash
python -m baselines.run_competitor_baselines --out-dir runs/candidates --methods instructrag faithful_rag astute_rag_native robustrag chain_of_note xot reflexion_native
python -m baselines.arbiter --cache-dir runs/candidates
python -m baselines.run_handcoded_heuristic_router --baselines-dir runs/candidates --out-dir runs/candidates
python -m evaluation.compare --cache-dir runs/candidates --router-output runs/router/routed.jsonl --output runs/router/comparison.json
```

A subsequent review of the released code confirmed that the standalone Retrieval baseline uses `naive_rag`, while the router uses `prompted_rag` on the same material when both outputs are available. The two-call procedure described for Astute RAG in Table S13 matches the Reconcile action (`astute_rag`). The standalone Astute RAG implementation (`astute_rag_native`) defaults to four calls. Table S13 counts two calls for Reflection, while the released implementation reviews the supplied material in a single call. We apologize for the discrepancies in the reported call counts. These counts are used for cost estimation and do not enter the router’s decision rule or accuracy calculation.

`code/data_generation/` includes the evidence and reasoning-chain generation pipelines. For example, use the downloaded MedQA split to generate and filter a new evidence batch.

```bash
python -m data_generation.run_med_adv_pipeline --source-jsonl runs/sources/medqa.jsonl --out-dir runs/generated/evidence --per-type 12 --seed 42
python -m data_generation.run_reflection_adv_pipeline --source-jsonl runs/sources/medqa.jsonl --out-dir runs/generated/reasoning --per-type 12 --seed 42
```

Due to an implementation oversight, the `stage_a_entity_check` function in `med_adv_generator.py` does not receive the original question. Stage A checks passage length, truncation, and applicable year constraints without explicitly verifying the preservation of clinical entities against the original question. In Stage C, the judges assess the generated passage alongside the original question and answer options. We apologize for this oversight. Stage A is part of benchmark construction. Evaluation on the released benchmark uses the stored passages without rerunning this filtering stage.

Use `runs/sources/medreason.jsonl` for the MedReason variants. The published benchmark retains the accepted artifacts used for evaluation. Hosted model calls generate a new candidate matrix for each replication. The paper's point estimates and paired intervals use its original locked generations.

## Citation

```bibtex
@misc{zhang2026medtrustrouter,
  title = {Learning When to Trust Medical Knowledge: Regression-Safe Routing for Clinical Reasoning},
  author = {Zhang, Hui and Zeng, Yujia and Xin, Yuhao},
  year = {2026},
  eprint = {2610.19663},
  archivePrefix = {arXiv}
}
```

Project-authored materials are released under the [MIT License](LICENSE). Upstream dataset content is accessed under its source terms. See [dataset provenance](data/README.md).
