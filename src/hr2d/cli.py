"""Command line: ``hr2d run CONFIG.yaml [--resume] [--set key=value ...]``."""

from __future__ import annotations

import argparse
import os
import sys


def _open_log(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    log_file = open(os.path.join(out_dir, "run.log"), "a")  # noqa: SIM115 - kept open for the run

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    return log


def run_command(args):
    from .config import load_config
    from .driver import Driver

    overrides = list(args.set)
    if args.image_sign is not None:
        overrides.append(f"image_sign={args.image_sign}")
    config = load_config(args.config, overrides)
    _open_log(config.out_dir)(f"[cmd] {' '.join(sys.argv)}")
    Driver(config).run(resume=args.resume)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hr2d")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run Hartigan 2D classification")
    run.add_argument("config", nargs="?")
    run.add_argument(
        "--set",
        action="append",
        default=[],
        help="override a config value, e.g. --set n_classes=20 --set search.psi_step=10",
    )
    run.add_argument("--resume", action="store_true", help="continue from out_dir/checkpoint.pt")
    run.add_argument(
        "--image_sign",
        choices=["light-on-dark", "dark-on-light"],
        default=None,
        help="particle contrast in the images: light-on-dark (light particles on a dark "
        "background; the default, most datasets) or dark-on-light (inverted on loading)",
    )
    run.set_defaults(handler=run_command)

    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
