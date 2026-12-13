"""Prospective validation of rare-mode collapse with 60 new GMM seeds.

Only unbiased, fully synthetic recursion is trained. All seeds reach generation
100 before any is extended to generation 2000. The original study is untouched.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import gmm_experiment_common as core
from rare_metrics import RegionEvaluator
from run_rare_study import atomic_json, digest, fit_for_device


SEEDS = tuple(range(5, 65))  # Exclude the five exploratory seeds (0--4).
EARLY_END = 100
LATE_START = 500
FINAL_END = 2000
SAMPLE_SIZE = 2000
THRESHOLD = 0.1
CHECKPOINTS = sorted({1, 2, 5, 10, *range(20, FINAL_END + 1, 20)})


def checkpoint_path(output: Path, seed: int, generation: int) -> Path:
    return output / f"seed_{seed}" / f"generation_{generation:04d}.json"


def latest_checkpoint(output: Path, seed: int) -> int:
    present = [g for g in CHECKPOINTS if checkpoint_path(output, seed, g).is_file()]
    if present and present != CHECKPOINTS[:len(present)]:
        raise RuntimeError(f"Missing earlier checkpoint for seed {seed}; check its files.")
    return present[-1] if present else 0


def update_progress(output: Path, latest: dict[int, int], until: int,
                    active_seed: int | None = None) -> None:
    # The first-generation GMM is shared; only subsequent generations need fits.
    total = len(latest) * (until - 1)
    completed = sum(max(0, min(g, until) - 1) for g in latest.values())
    atomic_json(output / "progress.json", {
        "requested_until": until,
        "n_seeds": len(latest),
        "early_seeds_completed": sum(g >= EARLY_END for g in latest.values()),
        "full_seeds_completed": sum(g >= FINAL_END for g in latest.values()),
        "fits_at_saved_checkpoints": completed,
        "fits_requested": total,
        "percent_at_saved_checkpoints": 100 * completed / total,
        "active_seed": active_seed,
        "last_saved_generation_by_seed": latest,
        "complete": completed == total,
    })


def train_seed(args, evaluator, fitter, seed: int, target: int,
               latest: dict[int, int], first: dict) -> None:
    start = latest[seed]
    if start >= target:
        print(f"SKIP seed={seed} (saved through {start})", flush=True)
        return

    def save(generation, parameters, training):
        mass = evaluator.region_mass(parameters)
        if not np.isfinite(mass).all() or not np.isclose(mass.sum(), 1.0):
            raise FloatingPointError(f"Invalid region mass at seed={seed}, gen={generation}")
        payload = {**{k: v.tolist() for k, v in parameters.items()},
                   "seed": seed, "generation": generation,
                   "region_mass": mass.tolist(), "training": training}
        atomic_json(checkpoint_path(args.output, seed, generation), payload)
        latest[seed] = generation
        update_progress(args.output, latest, args.until, seed)

    if start == 0:
        previous = core.parameters(first)
        save(1, previous, first.get("training"))
        start = 1
    else:
        previous = core.parameters(core.read_json(checkpoint_path(args.output, seed, start)))

    started = time.perf_counter()
    for generation in range(start + 1, target + 1):
        # Same deterministic random streams, sampling, and full EM as the pilot.
        data, _ = core.sample(previous, core.random_stream(seed, generation, 0),
                              SAMPLE_SIZE, 1.0)
        fit_seed = int(core.random_stream(seed, generation, 1).integers(0, 2**32))
        previous, training = fitter(data, fit_seed, args)
        if not all(np.isfinite(v).all() for v in previous.values()):
            raise FloatingPointError(f"Invalid GMM at seed={seed}, gen={generation}")
        if generation in CHECKPOINTS:
            save(generation, previous, training)
            if generation in (2, 5, 10, target) or generation % 100 == 0:
                print(f"seed={seed} generation={generation}/{target} "
                      f"elapsed={time.perf_counter() - started:.1f}s", flush=True)


def export_survival(output: Path, seeds, target: int, rare: np.ndarray,
                    initial_mass: np.ndarray) -> None:
    """Export each seed's observed first-passage survival, not hypothesis tests."""
    rows = []
    for seed in seeds:
        alive = np.ones(len(initial_mass), dtype=bool)
        for generation in (g for g in CHECKPOINTS if g <= target):
            saved = core.read_json(checkpoint_path(output, seed, generation))
            alive &= np.asarray(saved["region_mass"]) >= THRESHOLD * initial_mass
            rows.append({"seed": seed, "generation": generation,
                         "rare_survival": float(alive[rare].mean()),
                         "common_survival": float(alive[~rare].mean())})
    target_path = output / f"survival_per_seed_{target:04d}.csv"
    temp = target_path.with_suffix(".tmp")
    core.write_csv(temp, rows)
    temp.replace(target_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=int, choices=(EARLY_END, FINAL_END),
                        default=FINAL_END, help="Stop after all seeds reach this generation.")
    parser.add_argument("--output", type=Path,
                        default=core.ROOT / "outputs/collapse_validation")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.output = args.output.resolve()

    manifest = {
        "version": 1,
        "device": args.device,
        "seeds": list(SEEDS),
        "pilot_seeds_excluded": list(range(5)),
        "shared_first_generation": True,
        "mode": "fully_synthetic", "lambda": 1.0, "sample_size": SAMPLE_SIZE,
        "n_real_per_generation": 0, "fit": core.FIT,
        "first_model_sha256": digest(core.FIRST_MODEL),
        "true_config_sha256": digest(core.TRUE_CONFIG),
        "checkpoints": CHECKPOINTS,
        "threshold_ratio": THRESHOLD,
        "threshold_reference": "generation-1 region mass; first observed crossing",
        "primary_analysis": {"group": "rare", "window": [1, EARLY_END],
                             "statistic": "RMST", "alternative": "GMM lower",
                             "alpha": 0.05},
        "secondary_analysis": {"group": "rare", "window": [LATE_START, FINAL_END],
                               "statistic": "time-averaged survival",
                               "equivalence_margin": 0.02,
                               "sensitivity_margin": 0.05},
    }
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        if core.read_json(manifest_path) != manifest:
            parser.error("Output manifest differs; choose a new output directory.")
    elif args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is nonempty and has no matching manifest.")
    else:
        atomic_json(manifest_path, manifest)

    latest = {seed: latest_checkpoint(args.output, seed) for seed in SEEDS}
    update_progress(args.output, latest, args.until)
    first = core.read_json(core.FIRST_MODEL)
    evaluator = RegionEvaluator(overlap_power=11)
    initial_mass = evaluator.region_mass(core.parameters(first))
    fitter = fit_for_device(args)
    targets = [EARLY_END, FINAL_END] if args.until == FINAL_END else [EARLY_END]
    print(f"Validation: {len(SEEDS)} new seeds ({SEEDS[0]}--{SEEDS[-1]}), "
          f"target={args.until}, output={args.output}", flush=True)
    with threadpool_limits(limits=1):
        for target in targets:
            for seed in SEEDS:
                train_seed(args, evaluator, fitter, seed, target, latest, first)
            export_survival(args.output, SEEDS, target, evaluator.rare, initial_mass)
            update_progress(args.output, latest, args.until)
            print(f"COMPLETE: all {len(SEEDS)} seeds reached generation {target}", flush=True)


if __name__ == "__main__":
    main()
