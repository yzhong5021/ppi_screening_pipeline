"""Entrypoint for running from CLI. Options: run pipeline or generate final report (both requires just config as argument) ."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .records import load_config

def main(argv=None):
    parser = argparse.ArgumentParser(prog="ppi-pipeline", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["run", "report"]:
        child = commands.add_parser(name)
        child.add_argument("--config", type=Path, required=True)
        if name == "run":
            child.add_argument(
                "--resume",
                action="store_true",
                help="Reuse valid completed work (also the normal default)",
            )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config)
    if args.command == "run":
        from .pipeline import run

        run(config)
    else:
        from .final_report import write_report

        write_report(config)


if __name__ == "__main__":
    main()
