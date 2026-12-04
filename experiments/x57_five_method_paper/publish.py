"""Publish a completed Formal320 run to its own result branch."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .run import ROOT, BUDGET, calls, launcher_module
else:
    from run import ROOT, BUDGET, calls, launcher_module


def publish(output, *, expected_calls=None, extra_patterns=()):
    report = json.loads((output / "report.json").read_bytes())
    expected = calls(BUDGET) if expected_calls is None else expected_calls
    if report["status"] != "complete" or report["settled_total"] != expected:
        raise ValueError("Only a complete Formal320 campaign can be archived")
    code = json.loads((output / "run_plan.json").read_bytes())["code_sha"]
    launcher = launcher_module()
    git = launcher.git
    branch = f"refs/heads/results/{output.name}"
    existing = git(ROOT, "ls-remote", "origin", branch).decode().split()
    if existing:
        return existing[0]
    with TemporaryDirectory(prefix="x57-formal320-archive-") as directory:
        tree = Path(directory) / "tree"
        git(ROOT, "worktree", "add", "--detach", str(tree), code)
        try:
            target = tree / "results" / output.name
            target.mkdir()
            for pattern in ("run_plan.json", "distance_47.5.json", "report.json",
                            "summary_*.json", "paired_*.csv", "*.launch.log", "launch.*.log", *extra_patterns):
                for file in output.glob(pattern):
                    shutil.copy2(file, target / file.name)
            # Split by seed to stay below the GitHub per-file limit.
            logs = {}
            try:
                with (output / "calls.jsonl").open("rb") as ledger:
                    for line in ledger:
                        seed = json.loads(line)["seed"]
                        if seed not in logs:
                            logs[seed] = gzip.open(target / f"calls_{seed}.jsonl.gz", "wb")
                        logs[seed].write(line)
            finally:
                for stream in logs.values():
                    stream.close()
            git(tree, "add", "--", str(target))
            git(tree, "commit", "-m", f"Archive X-57 Formal320 {output.name}")
            sha = git(tree, "rev-parse", "HEAD").decode().strip()
            subprocess.run([launcher.git_exe(), "-C", str(tree), "push", "origin", f"{sha}:{branch}"], check=True)
            if git(tree, "ls-remote", "origin", branch).decode().split()[0] != sha:
                raise RuntimeError("Published result ref did not match the archive commit")
            return sha
        finally:
            git(ROOT, "worktree", "remove", str(tree))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(publish(parser.parse_args().output.resolve()))
