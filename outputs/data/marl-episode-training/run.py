"""Start the independent training jobs, then evaluate and plot the finished run."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
METHODS = ("counterfactual", "mappo", "qmix", "ippo")


def run(script, *arguments, log=None, python=sys.executable):
    command = [str(python), "-u", str(ROOT / script), *arguments]
    env = {**os.environ, "PYTHONPATH": str(WORKSPACE / "src")}
    subprocess.run(command, cwd=WORKSPACE, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def train(method):
    directory = ROOT / method
    directory.mkdir(exist_ok=True)
    with (directory / "worker.log").open("a", encoding="utf-8") as log:
        for attempt in range(2):
            try:
                run("train.py", method, log=log)
            except subprocess.CalledProcessError:
                if attempt or not (directory / "resume.pt").exists():
                    raise
            else:
                return method
    raise RuntimeError(f"{method} did not complete")


if __name__ == "__main__":
    run("train.py", "prepare")
    with ThreadPoolExecutor(max_workers=len(METHODS)) as workers:
        jobs = [workers.submit(train, method) for method in METHODS]
        for job in jobs:
            print(f"{job.result()} completed", flush=True)
    run("train.py", "evaluate")
    plot_python = Path(os.environ.get("CLTRAJ_PLOT_PYTHON", WORKSPACE / ".venv" / "Scripts" / "python.exe"))
    run("report.py", python=plot_python if plot_python.is_file() else sys.executable)
