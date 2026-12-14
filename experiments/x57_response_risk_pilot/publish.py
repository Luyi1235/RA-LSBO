"""Publish a complete response risk pilot run and verify the returned remote commit."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.x57_response_risk_pilot.run import END, ROOT, TOTAL, official, read, write


def publish(output, expected=TOTAL):
    report = read(output / "report.json")
    if report["checkpoint"] != END or report["status"] != "complete" or report["settled_total"] != expected:
        raise ValueError("Expected a complete 64-evaluation report")
    code = read(output / "run_plan.json")["code_sha"]
    launcher = official.launcher_module()
    git = launcher.git
    branch = f"refs/heads/results/{output.name}"
    with TemporaryDirectory(prefix="x57-response-risk-archive-") as directory:
        tree = Path(directory) / "tree"
        git(ROOT, "worktree", "add", "--detach", str(tree), code)
        try:
            target = tree / "results" / output.name
            target.mkdir()
            for pattern in ("validation*.json", "validation_predictions.csv",
                            "run_plan.json", "distance_47.5.json", "report.json", "summary_*.json", "progress.json",
                            "per_seed_*.csv", "paired_*.csv", "predictions_*.csv", "progress.json", "launch.*.log"):
                for path in output.glob(pattern):
                    shutil.copy2(path, target / path.name)
            for path in output.parent.glob(f"{output.name}.launch.*.log"):
                shutil.copy2(path, target / path.name)
            with (output / "calls.jsonl").open("rb") as stream:
                logs = {}
                try:
                    for line in stream:
                        seed = json.loads(line)["seed"]
                        if seed not in logs:
                            logs[seed] = gzip.open(target / f"calls_{seed}.jsonl.gz", "wb")
                        logs[seed].write(line)
                finally:
                    for log in logs.values():
                        log.close()
            git(tree, "add", "--", str(target))
            git(tree, "commit", "-m", f"Archive X-57 cold-start response risk pilot batch {output.name}")
            sha = git(tree, "rev-parse", "HEAD").decode().strip()
            subprocess.run([launcher.git_exe(), "-C", str(tree), "push", "origin", f"{sha}:{branch}"], check=True)
            if git(tree, "ls-remote", "origin", branch).decode().split()[0] != sha:
                raise RuntimeError("Archive commit differs from remote result branch")
            write(output / "published.json", dict(sha=sha, branch=branch))
            return sha
        finally:
            git(ROOT, "worktree", "remove", str(tree))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(publish(parser.parse_args().output.resolve()))
