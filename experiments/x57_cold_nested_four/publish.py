"""Publish a complete four-arm run and verify the returned remote commit."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.x57_cold_nested_four.run import END, ROOT, calls, official, read


def publish(output):
    report = read(output / "report.json")
    if report["checkpoint"] != END or report["status"] != "complete" or report["settled_total"] != calls(END):
        raise ValueError("Expected a complete 64-evaluation report")
    code = read(output / "run_plan.json")["code_sha"]
    launcher = official.launcher_module()
    git = launcher.git
    branch = f"refs/heads/results/{output.name}"
    with TemporaryDirectory(prefix="x57-nested-four-archive-") as directory:
        tree = Path(directory) / "tree"
        git(ROOT, "worktree", "add", "--detach", str(tree), code)
        try:
            target = tree / "results" / output.name
            target.mkdir()
            for pattern in ("run_plan.json", "distance_47.5.json", "report.json", "summary_*.json", "progress.json",
                            "per_seed_*.csv", "paired_*.csv", "sign_rerank_*.csv", "*.launch.*.log", "launch.*.log"):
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
            git(tree, "commit", "-m", f"Archive X-57 cold-start four-arm batch {output.name}")
            sha = git(tree, "rev-parse", "HEAD").decode().strip()
            subprocess.run([launcher.git_exe(), "-C", str(tree), "push", "origin", f"{sha}:{branch}"], check=True)
            if git(tree, "ls-remote", "origin", branch).decode().split()[0] != sha:
                raise RuntimeError("Archive commit differs from remote result branch")
            (output / "published.json").write_text(json.dumps(dict(sha=sha, branch=branch)) + "\n", encoding="ascii")
            return sha
        finally:
            git(ROOT, "worktree", "remove", str(tree))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(publish(parser.parse_args().output.resolve()))
