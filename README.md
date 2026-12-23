# EEG dementia classification across recording conditions

This repository contains Python code for comparing EEG classifiers on eyes-closed rest and eyes-open photic stimulation. The three diagnostic groups are Alzheimer's disease, frontotemporal dementia and healthy controls.

## What is included

- Preprocessing, signal quality checks and feature extraction in [scripts](scripts/).
- Training and evaluation code for source-only CNN, DANN, CDAN, ablations, paired distillation and resting-only comparisons.
- [Aggregate classification metrics](results/phase7/classification.csv) by model and condition and [aggregate efficiency and alignment metrics](outputs/phase6b_efficiency/20261218T144217043061Z/combined_results.csv) by model. These summaries cover eleven configurations, five seeds and five participant-disjoint folds. Balanced accuracy is the mean of the three class recalls. The photic evaluation gives equal weight to each observed flash rate per participant.

## Environment

Run from the repository root. The experiments used Python 3.13 and PyTorch 2.11.0.

~~~sh
python -m venv venv
# PowerShell
.\venv\Scripts\Activate.ps1
# Linux users can activate with source venv/bin/activate instead.
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
~~~

For CUDA 12.8, use the PyTorch index https://download.pytorch.org/whl/cu128 in place of the CPU index.

## Recordings and exploratory analysis

Obtain the versioned snapshots directly from OpenNeuro. [ds004504](https://doi.org/10.18112/openneuro.ds004504.v1.0.9) contains resting EEG. [ds006036](https://doi.org/10.18112/openneuro.ds006036.v1.1.0) contains eyes-open EEG with photic stimulation. The datasets share participants. Always keep both conditions for each person in the same outer fold.

~~~sh
python -m pip install openneuro-py
openneuro-py download --dataset=ds004504 --tag=1.0.9 --target-dir=./data/ds004504
openneuro-py download --dataset=ds006036 --tag=1.1.0 --target-dir=./data/ds006036
python scripts/phase1_eda.py --output outputs/eda
~~~

The exploratory analysis uses [phase1_config.json](phase1_config.json). It does not generate the audited training splits.

## Training with local inputs

A fresh clone supports code inspection, aggregate comparisons and exploratory analysis after download. Exact training and replay require additional local files. Participant-level manifests, exclusions, fold assignments, window tables, predictions, checkpoints and run archives are deliberately excluded from version control.

- Restore the reviewed input tables under `baseline_inputs/` and the packed photic window manifest at `results/photic_coverage/packed_candidates.csv`. Controlled training also checks its window inventory against `results/supervised_photic_reference/20261210T054820862667Z_full/windows.csv`. Some analyses also require the original local run directories.
- The recovery and resting audits use `baseline_inputs/local_exclusions.json`. This local configuration holds the reviewed quarantine, post-reset and shared-origin identifiers and the additional training-only cohort. Never infer these from evaluation scores.
- Use the same participant partitions across model comparisons. Do not bypass missing-input or checksum checks. Without the local inputs, exact reproduction of the archived runs is unavailable.

With the corresponding local inputs in place, validate the controlled setup first, then run training on a CUDA device.

~~~sh
python scripts/train_controlled_da.py --device cpu
python scripts/train_controlled_da.py --train --device cuda
python scripts/train_da_ablations.py --train --device cuda
python scripts/train_controlled_distillation.py --train --device cuda
~~~

Keep generated files local. Review staged paths and contents before each push. Only the two designated aggregate CSVs are tracked in the output directories.
