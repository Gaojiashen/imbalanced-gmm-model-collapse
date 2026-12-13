"""Regenerate the historical first-generation parameters, without legacy metrics."""
import argparse
from pathlib import Path

import gmm_experiment_common as core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=core.INITIAL)
    parser.add_argument("--output", type=Path, default=core.FIRST_MODEL)
    parser.add_argument("--fit-seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; keep the original initial model or choose another path.")
    p, training = core.fit_cpu(core.read_input(args.input), args.fit_seed, None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    core.write_json(args.output, {**{k: v.tolist() for k,v in p.items()},
                                  "generation": 1, "training": training})


if __name__ == "__main__":
    main()
