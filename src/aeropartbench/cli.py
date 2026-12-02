"""Train with regional pressure guidance and score CFD surface predictions."""
import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

from .api import score_npz


def json_ready(value):
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _score(args):
    record = score_npz(args.input, dataset=args.dataset, units=args.units, q=args.q)
    content = json.dumps(json_ready(record), indent=2, allow_nan=False)
    if args.output is None:
        print(content)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content + "\n")
    print(f"Scored {record['n_valid']} valid cells; G/B/W = "
          f"{record['force.G_counts']:.6g}/{record['force.B_counts']:.6g}/"
          f"{record['force.W_counts']:.6g} counts")


def _save_npz(path, arrays):
    if path.suffix != ".npz":
        raise ValueError("--output must end in .npz.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _score_demo(args):
    from ._scoring_demo import run

    arrays = run()
    if args.output is not None:
        _save_npz(args.output, arrays)


def _train_demo(args):
    if find_spec("torch") is None:
        raise ValueError("Install training support with python -m pip install -r requirements.txt.")
    from .training.demo import run

    run(args.steps, args.weight, args.output, from_scratch=args.from_scratch, device=args.device)


def _prepare_star(args):
    if any(find_spec(module) is None for module in ("pyvista", "scipy", "vtk")):
        raise ValueError("Install DrivAerStar support with python -m pip install '.[drivaerstar]'.")
    from .preprocessing.drivaerstar import prepare

    arrays = prepare(args.mesh, args.samples)
    _save_npz(args.output, arrays)
    print(f"Prepared {arrays['mask'].sum():,} valid cells in {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    score = commands.add_parser("score", help="Score an aligned CFD surface NPZ")
    score.add_argument("input", type=Path, help="Aligned NPZ with predictions, reference and geometry")
    score.add_argument("--dataset", choices=("star", "ml"), required=True)
    score.add_argument("--units", choices=("coef", "Pa"), required=True)
    score.add_argument("--q", type=float, help="Dynamic pressure in Pa (defaults to dataset value)")
    score.add_argument("--output", type=Path, help="JSON file (prints JSON if omitted)")
    score.set_defaults(run=_score)

    training = commands.add_parser("train-demo", help="Run three matched training arms on synthetic data")
    training.add_argument("--steps", type=int, default=160, help="Updates per arm (default: 160)")
    training.add_argument("--weight", type=float, default=0.25, help="Pressure term weight (default: 0.25)")
    training.add_argument("--from-scratch", action="store_true", help="Start all arms from the same random weights")
    training.add_argument("--device", default="cpu", help="Training device: cpu, cuda, or cuda:<index> (default: cpu)")
    training.add_argument("--output", type=Path, help="Optional metrics JSON")
    training.set_defaults(run=_train_demo)

    demo = commands.add_parser("score-demo", help="Score a four-cell analytical example")
    demo.add_argument("--output", "--write-npz", type=Path, help="Optional example NPZ")
    demo.set_defaults(run=_score_demo)

    prepare = commands.add_parser("prepare-star", help="Map sampled predictions to a DrivAerStar surface")
    prepare.add_argument("--mesh", required=True, type=Path, help="Original surface VTK")
    prepare.add_argument("--samples", required=True, type=Path, help="Sample predictions and part labels NPZ")
    prepare.add_argument("--output", required=True, type=Path, help="Aligned scoring NPZ")
    prepare.set_defaults(run=_prepare_star)

    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens:
        parser.print_help()
        return
    if tokens[0] not in commands.choices and tokens[0] not in ("-h", "--help"):
        # Accept the input path as shorthand for the score subcommand.
        tokens.insert(0, "score")
    args = parser.parse_args(tokens)
    try:
        args.run(args)
    except (OSError, KeyError, ValueError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
