"""Entry point for the configured CL experiments."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from .config import load_config
from .records import write_json


def _parser():
    parser = argparse.ArgumentParser(prog="python -m cltraj.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("experiment", help="Run the configured CL study")
    experiment.add_argument("phase", choices=("city-crossing", "preflight", "main", "map-ablation", "fingerprint-quality",
                                               "fingerprint-resolution", "pressure", "sensitivity", "scale"))
    experiment.add_argument("--config", type=Path, default=Path("configs/experiments/counterfactual_mappo.json"))
    experiment.add_argument("--cache-dir", type=Path, default=Path(".cache/maps"))
    experiment.add_argument("--output", type=Path, help="New directory for this run")
    experiment.add_argument("--main-run", type=Path, help="Main comparison output for frozen policies or traces")
    experiment.add_argument("--checkpoint", type=Path, help="Frozen Actor checkpoint for the city-crossing comparison")
    experiment.add_argument("--factor", help="One sensitivity or scale factor from the experiment configuration")
    experiment.add_argument("--max-steps", type=int, help="Override the configured training-step budget")
    experiment.add_argument("--seed", type=int, help="Use one of the training seeds")
    experiment.add_argument("--device", default="cpu")
    return parser


def _run(args):
    config = load_config(args.config)
    threads = str(config["reproducibility"]["blas_threads"])
    os.environ["OPENBLAS_NUM_THREADS"] = threads
    os.environ["OMP_NUM_THREADS"] = threads
    from .study import experiment_protocol, run_experiment

    experiment_protocol(config)
    needs_torch = args.phase in ("city-crossing", "main", "map-ablation", "pressure", "scale")
    needs_torch |= args.phase == "sensitivity" and args.factor != "sync-residual"
    if needs_torch:
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            raise ValueError("Install PyTorch with uv sync --extra training to run this phase") from error
    output = args.output
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        output = Path("runs") / f"cl-{args.phase}-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    arguments = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    write_json(output / "effective_config.json", {**config.snapshot(), "arguments": arguments})
    seeds = config["reproducibility"]["training_seeds"] if args.seed is None else [args.seed]
    if args.phase == "city-crossing" and args.seed is None:
        seeds = [config["reproducibility"]["baseline_seed"]]
    summary = run_experiment(config, args.cache_dir, output, args.phase, seeds=seeds, max_steps=args.max_steps,
                             device=args.device, main_run=args.main_run, factor=args.factor, checkpoint=args.checkpoint)
    write_json(output / "summary.json", summary)
    print(json.dumps({"output": str(output), "phase": args.phase}, ensure_ascii=False))
    return 0


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.factor is not None and args.phase not in ("sensitivity", "scale"):
        parser.error("--factor applies only to sensitivity and scale")
    if args.max_steps is not None and args.phase in ("city-crossing", "preflight", "fingerprint-quality",
                                                    "fingerprint-resolution", "pressure"):
        parser.error(f"{args.phase} does not use a training-step budget")
    if args.phase == "city-crossing":
        if args.checkpoint is None or not args.checkpoint.is_file():
            parser.error("city-crossing requires an existing --checkpoint file")
    elif args.checkpoint is not None:
        parser.error("--checkpoint applies only to city-crossing")
    try:
        return _run(args)
    except (ValueError, OSError, KeyError) as error:
        print(f"cltraj: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
