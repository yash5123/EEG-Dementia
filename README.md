# EEG dementia classification across recording conditions

This project tests whether a model trained on eyes-closed resting EEG can distinguish Alzheimer's disease (AD), frontotemporal dementia (FTD) and healthy controls (HC) during eyes-open photic stimulation. The controlled comparison varies the training objective while keeping the inference network, people, windows, folds and seeds fixed.

**Start here** — [Results directory](results/aggregate/) · [All controlled scores](results/aggregate/controlled/summary.csv) · [Paired comparisons](results/aggregate/statistics/contrasts.csv) · [Additional evaluations](results/aggregate/additional/classification.csv)

## Check the results without EEG or a GPU

Run from the repository root with Python 3.13. This check uses only the standard library.

~~~sh
python scripts/verify_aggregates.py
~~~

The [verifier](scripts/verify_aggregates.py) checks the [file digests](results/aggregate/SHA256SUMS), recalculates classification metrics from confusion counts, checks the seed means and sample standard deviations, and verifies the paired differences, Holm adjustments and alignment summaries. It also checks agreement with the compact [classification](results/phase7/classification.csv) and [compute](outputs/phase6b_efficiency/20261218T144217043061Z/combined_results.csv) tables.

Participant pairings are necessary to regenerate the bootstrap intervals and raw paired p-values. The aggregate files alone cannot recover those pairings. The training and analysis steps below generate local predictions for this purpose.

## Controlled results

Each entry is the mean across five seeds. For each seed, the five held-out folds are pooled before computing participant-level scores. Balanced accuracy (BA) is the mean recall across the three diagnoses. The ± values are the sample standard deviations between seeds in percentage points.

| Configuration | Full rest BA | Matched rest BA | Photic BA ± SD | Photic macro-F1 |
|---|---:|---:|---:|---:|
| Source CNN | 70.62% | 64.18% | 57.88 ± 2.98% | 57.55% |
| DANN | 71.00% | 62.33% | 58.29 ± 2.88% | 57.75% |
| CDAN | 71.09% | 63.03% | 56.91 ± 3.17% | 56.65% |
| DANN without gradient reversal | 70.86% | 64.18% | 57.88 ± 2.98% | 57.55% |
| CDAN + entropy weighting | 70.61% | 62.92% | 56.31 ± 4.36% | 56.00% |
| CDAN + CORAL | 71.10% | 63.41% | 56.05 ± 3.83% | 55.82% |
| CDAN + information maximization (IM) | 70.60% | 62.44% | 56.76 ± 3.54% | 56.61% |
| CDAN + CORAL + IM | 70.85% | 62.69% | 56.52 ± 3.47% | 56.38% |
| CDAN + entropy weighting + CORAL + IM | 70.86% | 62.94% | 56.76 ± 3.54% | 56.59% |
| Paired distillation | 70.63% | 64.81% | 60.75 ± 3.87% | 60.05% |
| EMG-robust paired distillation | 68.40% | 64.39% | 60.62 ± 3.07% | 59.80% |

**Interpretation.** DANN changed photic BA by +0.41 percentage points relative to the source CNN (95% paired interval −2.51 to +3.34). CDAN changed it by −0.97 points (−4.11 to +2.05). Paired distillation used known same-person links between training conditions and achieved the highest mean photic BA in this comparison. Its difference from the source CNN was +2.87 points (−2.57 to +8.52). These intervals include zero. Seven of 330 tests passed Holm correction at 0.05, all for condition identification. Closer feature distributions did not consistently improve diagnosis.

### Result files and units

| Directory | Contents |
|---|---|
| [Controlled comparison](results/aggregate/controlled/) | Training settings, epoch losses averaged over 25 fits per arm, [165 seed scores](results/aggregate/controlled/by_seed.csv) and [confusion counts](results/aggregate/controlled/confusion.csv). Each cell named `true_AD_pred_FTD` counts recorded AD classified as FTD. |
| [Alignment](results/aggregate/alignment/) | Fold and seed results for feature discrepancy (MMD² and CORAL), held-out domain and diagnostic probes, and class separation. Domain BA measures identification of the recording condition. |
| [Statistics](results/aggregate/statistics/) | [66 scores with intervals](results/aggregate/statistics/scores.csv), 55 model pairs across six endpoints and 110 alignment comparisons. Differences are arm minus reference. `p_raw` is the exact sign-swap p-value, `p_mc` a simulation check and `p_holm_all_330` the adjusted value. Intervals use 100,000 stratified participant resamples. |
| [Compute](results/aggregate/compute/) | [Parameter counts, operations and latency](results/aggregate/compute/efficiency.csv), teacher and student times and checkpoint replay checks. All 11 models use 59,981 inference parameters. One prepared 19 × 1,000 window, batch size one, one CPU thread on an i7-13620H or synchronized RTX 4050 Laptop GPU. Timings exclude preprocessing, transfers and pooling. Dense FLOPs count two per MAC. FFTs are reported separately. |
| [Overlap sensitivity](results/aggregate/overlap_excluded/) | Source CNN, DANN and CDAN after additionally masking all 13 uncertain shared spans. This leaves 69 paired participants. `comparison.csv` reports percentage scores and percentage-point differences for the full and common cohorts. |
| [Additional evaluations](results/aggregate/additional/) | [349 classification rows](results/aggregate/additional/classification.csv) across 54 experiment families, [155 paired contrasts](results/aggregate/additional/contrasts.csv), binary endpoints, repeated splits, duration, frequency, signal quality, ICA, pooling and refit benchmarks. |

Scores in CSVs are fractions unless marked `_pp` or explicitly described as percentages. In the additional contrasts, `delta`, `low` and `high` are fractions. Blank cells denote unavailable or inapplicable measures. In artifact analyses, counts such as `13/28` are group totals. The training curves use different loss terms for different objectives.

### Reading the additional experiments

Use `experiment`, `run`, `protocol`, `variant` and `condition` together. The run column distinguishes configurations, refits and restricted subsets. `eyes_closed` is full rest and `eyes_closed_matched` uses a smaller resting sample. The controlled `photic_equal_rate` score averages probabilities within each observed flash rate before averaging across rates. A plain `photic` label follows the individual experiment's pooling rule. Some comparisons use different numbers of windows or additional training participants.

- `extra87` includes 14 additional resting participants for training only. For example, Connectivity CDAN achieved 76.23% full-rest BA in five-fold evaluation. Its leave-one-subject-out (LOSO) BA was 67.06%.
- `duration_blend` averages the original 2 s and a 1.6 s model's probabilities equally. The exploratory strict blend reached 69.62% photic BA in five folds and 59.92% under LOSO. These results use different protocols from the controlled seed means.
- `reverse_transfer` trains on photic EEG. `resting_stack_and_binary` includes exploratory stacking with cross-fold dependencies. Do not use those stacking rows for confirmatory comparisons.
- The [refit benchmark](results/aggregate/additional/refit_efficiency.csv) compares individual networks and multi-network inference on the common packed photic set. It is separate from the single-network controlled benchmark.

## Reproduce the controlled experiment

### 1. Environment

The reference environment used Python 3.13.9, PyTorch 2.11.0 and CUDA 12.8. From the repository root, create and activate a virtual environment.

~~~sh
python -m venv venv
~~~

PowerShell uses `.\venv\Scripts\Activate.ps1`. On Linux use `source venv/bin/activate`. Then install the dependencies.

~~~sh
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install openneuro-py==2026.9.1
~~~

For CPU execution, replace `cu128` with `cpu` and use `--device cpu`. The hardware-specific efficiency benchmark checks for the reference RTX 4050.

### 2. Download and prepare local inputs

Use [OpenNeuro ds004504 v1.0.9](https://doi.org/10.18112/openneuro.ds004504.v1.0.9) for eyes-closed rest and [ds006036 v1.1.0](https://doi.org/10.18112/openneuro.ds006036.v1.1.0) for eyes-open photic stimulation. Both datasets cover the same 88 people.

~~~sh
openneuro-py download --dataset=ds004504 --tag=1.0.9 --target-dir=./data/ds004504
openneuro-py download --dataset=ds006036 --tag=1.1.0 --target-dir=./data/ds006036
python scripts/prepare_controlled_inputs.py
python scripts/run_controlled.py baseline
~~~

The [input builder](scripts/prepare_controlled_inputs.py) reads the raw recordings, compares the two conditions for shared signal, excludes confirmed shared spans and suspect intervals, and filters contiguous clean segments with a seven-second edge guard. It checks 2 s windows in both the recorded and common-average references. It retains open-eye stimulation at 5, 10, 15 and 20 Hz. The complete resting trace repeated in a photic file triggers quarantine. MMSE is excluded from the inputs.

The initial 221 grid-aligned photic windows determine eligibility and frequency coverage. The builder searches 5,000 allocations with seed 42 to balance diagnoses and flash-rate coverage. The controlled inventory contains 73 people (28 AD, 18 FTD, 27 HC), 24,829 resting windows and 255 packed photic windows. The 255 matched resting windows are a subset of full rest. Both conditions for a person stay in one fold. The runner checks a single digest over the complete ordered inventory and verifies raw files against the locally generated hash manifest.

Preparation writes to `baseline_inputs/` and refuses to overwrite an existing directory. Use a fresh checkout for this workflow. The optional `python scripts/phase1_eda.py --output outputs/eda` runs a separate exploratory analysis.

### 3. Train the models

~~~sh
python scripts/run_controlled.py baseline --device cuda --train
~~~

Use `--smoke` instead of `--train` for a one-fold, one-seed, one-epoch test. Follow-up runs need a completed full baseline. Replace the capitalized paths below with the actual output directories printed by the commands.

~~~sh
python scripts/run_controlled.py ablations --reference BASELINE_DIR --device cuda --train
python scripts/run_controlled.py distillation --reference BASELINE_DIR --device cuda --train
python scripts/run_controlled.py overlap --reference BASELINE_DIR --device cuda --train
~~~

The baseline stage trains the source CNN, DANN and CDAN. The ablation stage adds six variants and the distillation stage adds two students. The overlap stage is a separate sensitivity analysis. Each main configuration uses seeds 42, 137, 271, 509 and 811, five participant-disjoint folds and 25 epochs. Only training participants supply target windows. The paired teacher uses resting data from the training partition. Exact numerical results can vary across hardware and library builds.

### 4. Evaluate complete local runs

~~~sh
python scripts/analyze_controlled.py check --baseline BASELINE_DIR --ablations ABLATION_DIR --distillation DISTILLATION_DIR
python scripts/analyze_controlled.py aggregate --baseline BASELINE_DIR --ablations ABLATION_DIR --distillation DISTILLATION_DIR
python scripts/analyze_controlled.py alignment --baseline BASELINE_DIR --ablations ABLATION_DIR --distillation DISTILLATION_DIR --device cuda
python scripts/analyze_controlled.py statistics --baseline BASELINE_DIR --ablations ABLATION_DIR --distillation DISTILLATION_DIR --alignment ALIGNMENT_DIR
python scripts/analyze_controlled.py compute --baseline BASELINE_DIR --ablations ABLATION_DIR --distillation DISTILLATION_DIR --alignment ALIGNMENT_DIR
~~~

Keep run directories under `outputs/`. The check stage validates the inputs and loads all 275 checkpoints. The aggregate stage writes seed metrics, confusion counts and summaries to `outputs/aggregate_runs/`. Alignment generates fold-specific features and probes. The statistics stage recomputes participant-paired tests. Compute is optional and runs timing trials on the reference hardware.

## Scope and privacy

[verify_phase7.py](scripts/verify_phase7.py) and [export_aggregates.py](scripts/export_aggregates.py) are maintainer tools for the complete local archive. They require original run folders. The controlled input builder covers the main 11 configurations and the overlap sensitivity run. Separate exploratory, LOSO and recovery workflows can require other local inputs or checkpoints. Their aggregate scores are included for inspection.

Keep recordings, local manifests, participant predictions, checkpoint files, embeddings and logs off Git. This project distributes code and aggregate measurements. The results are from one repeatedly studied cohort and do not establish clinical validity.
