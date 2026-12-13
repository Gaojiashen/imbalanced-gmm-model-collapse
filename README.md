# Rare-mode collapse and class-dependent synthetic data utility

GAO Jiashen, HKUST MSDM 5003 (Stochastic Processes and Applications), 2026.

A controlled study of recursive Gaussian mixture models (GMMs) with five rare
modes (1% each) and twenty common modes (4.75% each). The experiments compare
neutral multinomial drift with GMM refitting, then measure how fixed versus
fresh real-data supply, synthetic sample count and sampling covariance scale
affect rare and common modes.

**Paper:** [PDF](paper/manuscript.pdf) · [editable manuscript](paper/manuscript.tex) ·
[slides](paper/GAOJiashen_Synthetic_Data_Utility.pptx)

## Results

- Five GMM seeds over 2,000 generations and 5,000 neutral paths: rare modes
  collapse earlier than common modes in both processes.
- Independent early validation: 60 new GMM seeds over generations 1–100 and
  600,000 neutral paths. Rare-mode RMST is 59.02 under neutral drift and
  59.60 under GMM fitting (one-sided Monte Carlo p = 0.619).
- Augmentation: 53 completed conditions, five seeds each, through generation
  2,000 (including three fully synthetic conditions and two real-only controls).
  With fresh real data, 19/24 rare-mode settings and 15/24 common-mode settings
  reduce density error relative to their matched controls.
- With 200 fresh real and 1,800 synthetic observations per generation at
  covariance scale lambda = 0.8, rare-mode error decreases 30.6% while common-mode
  error increases 25.9%. The equivalent real-only training sizes are 405 and
  154. These are finite-window comparisons in this controlled model.

## Install

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). The project locks its
dependencies in uv.lock. From the repository root:

    uv sync --locked
    uv run --locked python -B -m unittest discover -s tests -v

The original runs used CUDA on Windows. CPU training is supported via
--device cpu and does not require a CUDA-capable GPU. The Windows lock selects
the CUDA PyTorch build. CPU and GPU EM implementations follow the same recipe,
but their numerical trajectories need not be identical.

## Reproduce the reported results without training

The repository includes the 53 condition summaries, the calibration and neutral
drift results, and all 540 independent early-validation model checkpoints
(60 seeds × 9 observation times). The initial fitted GMM and true distribution
are included with their original hashes. No external datasets are required.

    uv run --locked python -B code/run_rare_study.py --phase summarize
    uv run --locked python -B paper/build_revised_figures.py

The first command regenerates the class-wise result tables and heatmaps from the
saved condition summaries. It uses the original CUDA manifest but does not
initialize a GPU. The second rebuilds all six revised report figures, including
the 600,000-path Monte Carlo test, from the supplied results. It does not fit
GMMs. The exact published figures and numerical tables are also supplied.

Optional: compile the included paper using a LaTeX installation from paper/:

    pdflatex manuscript.tex
    pdflatex manuscript.tex

## Refit models

The full experiment is computationally intensive. To refit all conditions
independently of saved results in a new output directory, use:

    uv run --locked python -B -u code/run_rare_study.py --phase all --device cuda --no-reuse --output outputs/reproduction

For CPU training change --device cuda to --device cpu and use a separate output
directory. To run the independent early validation with new fits:

    uv run --locked python -B -u code/run_collapse_validation.py --until 100 --device cuda --output outputs/validation_reproduction

Use --device cpu for CPU execution in a separate output directory. The long
2,000-generation extension is available with --until 2000; it is an additional
experiment beyond the completed 100-generation validation reported in the paper.

For a short CPU smoke run:

    uv run --locked python -B -u code/run_rare_study.py --phase all --device cpu --generations 3 --eval-every 2 --tail 2 --seeds 0 1 --synthetic-sizes 200 --lambdas 1 --calibration-sizes 100 200 --calibration-repeats 2 --overlap-power 7 --null-repeats 20 --no-reuse --output outputs/smoke

The smoke run exercises the training and analysis pipeline with reduced settings;
it is not the reported experiment.

To resume a run, repeat its original command with the same options and output
directory. Checkpoints save at generations 1, 2, 5, 10 and then every 20
generations by default. Manifests validate inputs and settings. For a full local
run with the original files, use:

    uv run --locked python -B -u code/run_rare_study.py --phase all
    uv run --locked python -B -u code/run_collapse_validation.py --until 2000

Saved compatible legacy models can be reused when present locally. The public
repository ships compact results and early validation checkpoints rather than
all historical and intermediate GMM trajectories. Full local checkpoints,
logs, environments and caches are excluded from Git.

## Layout

- code/: training, population metrics and experiment drivers.
- settings/: known 25-component target GMM.
- tests/: numerical and matched-training-design checks.
- outputs/datas/ and outputs/models/: initial real sample and reference fitted
  model.
- outputs/rare_class_study/: completed experiment summaries, calibration,
  survival and relative-benefit results.
- outputs/collapse_validation/: independent early validation checkpoint inputs.
- outputs/effective_sample_size/ and outputs/sampling_bias/: compatible
  historical recipe manifests for model reuse when original fits are available.
- paper/: revised report, editable sources, figures, presentation, and
  reproducible figure-building script.

## Evaluation

Population-based evaluation uses fixed Cartesian regions around the target
centers. For region A, D = integral_A |p - q| / P(A) is the normalized L1
density error. Region mass is evaluated by deterministic Gaussian CDF
quadrature and overlap by fixed scrambled Sobol conditional samples. Rare and
common groups average modes equally. The global error is true-mass weighted.

Relative benefit compares the final 500-generation average error with a paired
no-synthetic control. Positive values indicate reduced error. Equivalent real
sample size is interpolated against 400 direct real-only fits at eight training
sizes. Asterisk markers on benefit heatmaps indicate that the paired 95%
confidence interval includes zero. On equivalent-size heatmaps, asterisks
indicate that at least one seed fails the tail-stability screen. N/A indicates
no unique calibration match within the tested range.

The neutral collapse threshold is the first observed mass below 10% of the
first-generation mass. RMST integrates survival over the observation window.

