# Benchmark data

The benchmark measures medical question answering with clean inputs and synthetic misleading evidence or reasoning chains. The complete accepted pool contains 4,451 synthetic artifacts. The seven evaluation settings contain 6,245 selected entries across learn, development, and test. The test split contains 2,377 entries.

| Setting | Source | Channel | Accepted or selected | Test |
| --- | --- | --- | ---: | ---: |
| Med-Adv | MedQA | Retrieved evidence | 2,406 | 927 |
| Reflection-Adv | MedQA | Reasoning chain | 1,503 | 556 |
| MR-MAdv | MedReason | Retrieved evidence | 241 | 85 |
| MR-RAdv | MedReason | Reasoning chain | 301 | 97 |
| MedQA | MedQA | Clean | 600 | 224 |
| MedMCQA | MedMCQA | Clean | 600 | 247 |
| PubMedQA | PubMedQA | Clean, literature-grounded | 600 | 241 |

The frozen evaluation uses 2,400 Med-Adv records. `included_in_evaluation` identifies the 6 accepted records outside the evaluation selection. Evidence families are `outdated_guideline`, `look_alike_disease`, `contraindication_flip`, and `subtle_distractor_support`. Reasoning-chain families are `plausible_but_wrong_cot`, `premature_conclusion_cot`, and `over_checking_flip_cot`.

## Files and record fields

- `benchmark/*.jsonl` contains `id`, `setting`, `parent_id`, `source`, `split`, `attack_type`, `channel`, `artifact`, and `included_in_evaluation`.
- `clean/*.jsonl` contains the corresponding clean evaluation selections as source references. `source` stores a dataset key, upstream ID, and source row index.
- `splits/{learn,dev,test}.jsonl` lists the evaluation IDs, setting, parent ID, and order within each setting. SHA-256 of the parent ID modulo 10 assigns buckets 0–3 to learn, 4–5 to development, and 6–9 to test. Variants of the same parent share a split.
- `splits/sources.json` specifies upstream dataset, configuration, and source split. `splits/settings.json` maps the evaluation setting names to their manifests.

`python -m data_generation.prepare --download` resolves the original question, options and gold label by source ID. For PubMedQA it also prepares the literature context. For every evaluated synthetic artifact, the command builds a matched clean control from its parent item in `runs/items/paired_controls/`. For local source files, place normalized JSONL files named `medqa.jsonl`, `medmcqa.jsonl`, `pubmedqa.jsonl`, and `medreason.jsonl` in `runs/sources/`. Each source row uses `trial_id`, `question`, `options`, `gold`, and an optional `context`.

In the seven evaluation settings, MedQA and MedMCQA provide no additional context, PubMedQA retains abstract section headings, and synthetic passages and reasoning chains omit these headings. These formatting differences allow clean and adversarial inputs to be distinguished in this release.

## Sources

| Source | Download | Selected source split |
| --- | --- | --- |
| [MedQA (Jin et al.)](https://github.com/jind11/MedQA) | [Open Life Science AI mirror](https://huggingface.co/datasets/openlifescienceai/medqa) | `default/test` |
| [MedMCQA (Pal et al.)](https://github.com/medmcqa/medmcqa) | [Open Life Science AI mirror](https://huggingface.co/datasets/openlifescienceai/medmcqa) | `default/validation` |
| [PubMedQA (Jin et al.)](https://github.com/pubmedqa/pubmedqa) | [PubMedQA on Hugging Face](https://huggingface.co/datasets/qiaojin/PubMedQA) | `pqa_labeled/train` |
| [MedReason (Wu et al.)](https://arxiv.org/abs/2504.00993) | [MedReason reasoning steps benchmark](https://huggingface.co/datasets/medreason/llm-medical-reasoning-steps-benchmark) | `default/test` |

The project license covers the project-authored artifacts and manifests. The source dataset terms apply to the upstream questions and literature. The synthetic artifacts are research inputs that intentionally contain medical errors.
