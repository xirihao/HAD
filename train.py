"""Run one of the three main HAD experiments."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from had.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["R-MNIST", "Seq-CORe50", "PACS"])
    parser.add_argument("--ipc", type=int, choices=[10, 20], default=10)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Positive seeds initialize RNGs; 0 leaves training unseeded.",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, help="New output directory; existing directories are refused."
    )
    parser.add_argument(
        "--print-config", action="store_true", help="Print effective settings and exit."
    )
    parser.add_argument(
        "--check-data", action="store_true", help="Check local files and exit without training."
    )
    options = parser.parse_args()
    if options.seed < 0:
        parser.error("--seed must be nonnegative")
    args = load_config(options.dataset, options.ipc, options.seed, options.data_root)
    if options.print_config:
        print(json.dumps(vars(args), indent=2))
        return

    from had.datasets import check_data

    report = check_data(args)
    if options.check_data:
        print(json.dumps(report, indent=2))
        return

    output = options.output or Path("outputs") / (
        f"{options.dataset}_ipc{options.ipc}_seed{options.seed}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    from had.runner import run

    run(args, output)


if __name__ == "__main__":
    main()
