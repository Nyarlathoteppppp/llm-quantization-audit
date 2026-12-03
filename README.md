# LLM Quantization Audit

Companion results for *Global Compensation, Local Damage: Revealing and Repairing Early-Layer Quantisation Failures in Large Language Models*. The paired records in this repository let a reader check three experiments on a CPU without downloading model weights.

[Download the MLX repair patches](https://huggingface.co/Nyarlathoteppppp/Ripple-65B-MLX-repair-patches) · [Reproduce the results on CPU](#reproduce-the-results)

On 6,400 HellaSwag and MMLU questions, raising the first two attention output projections to 5 bits improved accuracy from 73.53% to 76.84% with 12.5 MiB of additional weights. A global scalar repair reached 76.45% at the original weight size.

![Ripple-65B MLX accuracy and added weight storage for the base and two repairs](assets/ripple-accuracy.png)

## Research contributors

- **[Bowen Xu](https://github.com/Nyarlathoteppppp)** designed and ran the experiments and analysed the results.
- **[Benhuang Liu](https://github.com/steinsgo)** contributed to research discussions and brainstorming, helped validate the results, and revised the manuscript, including the explanation of how the global correction works.

Bowen Xu and Benhuang Liu jointly wrote the manuscript and prepared the figures.

## Reproduce the results

Run from the repository root with Python 3. The point estimates use the standard library. The confidence intervals use NumPy.

```sh
python3 scripts/reproduce.py
python3 scripts/reproduce_denominator.py
python3 -m pip install numpy
python3 scripts/paired_intervals.py
```

| Comparison | Result |
|---|---:|
| Global correction on released Ripple (F minus Q) | +2.92 percentage points |
| Two early projections at 5 bits (P minus Q) | +3.31 points |
| Global correction after local repair (PF minus P) | +0.56 points |
| Same two projections recalibrated at 4 bits (G minus Q) | +3.66 points |
| Baseline errors corrected by both F and P | 289 of the 303 corrected by F |
| 3-bit Llama, first-three-block share of the all-block loss reduction | 97.8% |
| Ripple, denominator substitution share of the first-projection loss reduction | 33.1% |

## Reading the three data files

- `data/ripple-6400.csv` contains 3,200 HellaSwag validation items and 3,200 MMLU test items. Each row has the task, source-row ID, gold answer index and five predicted answer indices (0–3). Q is the released model. F multiplies the attention and feed-forward post-normalisation weights in all 80 blocks by 1/0.95. P upgrades the attention output projection in each of blocks 0 and 1 to 5 bits. PF combines P and F. G recalibrates the same two projections using GPTQ at 4 bits. Each comparison pairs the same items within each task, then weights the two task means equally. The interaction is (PF−P)−(F−Q). Its absorbed fraction is the negative interaction divided by F−Q. The interval script keeps the two tasks separate, pairs the arms in each resample, and uses 10,000 draws with a 97.5% interval for each of the two prespecified contrasts.
- `data/llama-documents.csv` records mean next-token NLL in nat/token for each of 64 C4 documents under the released Llama checkpoint and three scaling conditions (all blocks, first three blocks, and remaining blocks). The early share is the ratio of two paired mean changes. The unit of analysis is one document.
- `data/ripple-denominator.csv` records four paired mean NLLs on each of 128 C4 documents. Q uses the 4-bit projection vector and its own denominator. P0 uses the 5-bit vector and its own denominator. D uses the 4-bit vector with the 5-bit denominator, and N swaps in the opposite direction. The fraction is (D−Q)/(P0−Q) using document means.

`data/provenance.json` gives the pinned sources, data-file hashes and the hashes of the evaluation logs used to prepare the tables. The Ripple export script scores four answer choices from their token losses, normalises by character length on HellaSwag, and checks its choices against the frozen runs. The public tables carry IDs and reduced measurements. Benchmark prompts, candidate text, model weights and full token traces remain with their respective sources.

## Model repair utilities

For the global correction (F), we divide the post-attention and post-feedforward normalisation weights in every layer of the released 4-bit Ripple-65B-Preview port by 0.95. The edited weights occupy the same space and run in the stock runtime.

`scripts/hf_repair_release.py` extracts or applies exact tensor replacement patches for the global fold and the two-projection 5-bit repair. Use `python3 scripts/hf_repair_release.py --help` and its subcommand help for the required inputs. The utility needs a matching model export and receipts for extraction, or a base checkpoint and patch for application. The included CPU fixtures can be checked with `python3 -m pip install safetensors` followed by `python3 -m unittest discover -s scripts -p 'test_hf_repair_release.py'`.

Base weights and model architecture are credited to [Ricursive Intelligence](https://huggingface.co/ricursiveAI/Ripple-65B-Preview). The evaluated 4-bit MLX conversion is credited to [frogggias](https://huggingface.co/frogggias/Ripple-65B-Preview-MLX-4bit). Llama measurements use [the community MLX 3-bit checkpoint](https://huggingface.co/mlx-community/Llama-3.3-70B-Instruct-3bit). This repository contains statistical reanalysis code and a patch utility. Full inference runs require additional model, benchmark and evaluation assets.

## License and attribution

The original software in this repository is released under the [MIT License](LICENSE). The CSVs contain evaluation records identified by benchmark row. The software license grants no rights to upstream benchmark content or model weights. The benchmark sources and revisions are listed in [data/provenance.json](data/provenance.json). Consult the original [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag), [MMLU](https://huggingface.co/datasets/cais/mmlu), and [C4](https://huggingface.co/datasets/allenai/c4) repositories for their terms.
