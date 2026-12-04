"""Archive completed X-57 Formal320 risk ablations to their own result branch."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.x57_five_method_paper.publish import publish
from experiments.x57_formal320_ablation.preflight import NEW_CALLS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    for name in ("brier_by_seed.csv", "predictions.csv", "convergence.pdf", "paired_deltas.pdf"):
        if not (output / name).is_file():
            parser.error(f"Missing completed analysis: {name}")
    sha = publish(output, expected_calls=NEW_CALLS,
                  extra_patterns=("*predictions*.csv", "brier_by_seed.csv", "convergence.*",
                                  "paired_deltas.*", "errors.json", "progress.log",
                                  "*.recovery.log"))
    print(sha)


if __name__ == "__main__":
    main()
