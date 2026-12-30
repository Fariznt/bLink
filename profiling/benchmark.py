"""Run named benchmarks or diagnostic profiles from the repository root."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

from .workloads import CHAIN_CASES, DEFAULT_WORKLOADS, R_WORKLOAD, WORKLOADS, prepare


ROOT = Path(__file__).resolve().parents[1]
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMBA_NUM_THREADS", "STAN_NUM_THREADS", "BLIS_NUM_THREADS")


def arguments():
    """Parse the run label separately from the code path used to sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="result label, e.g. C, r or parallelism")
    parser.add_argument("--backend", choices=("package", "r"),
                        help="default is package, except for label r")
    parser.add_argument("--workload", action="append", choices=WORKLOADS,
                        help="repeat to select several workloads (default standard suite)")
    parser.add_argument("--profile", action="store_true", help="collect sampler phase times")
    parser.add_argument("--iterations", type=int, help="completed sweeps per chain")
    parser.add_argument("--chains", type=int, help="override the workload's chain count")
    parser.add_argument("--threads", type=int, default=1, help="sampler thread budget (default 1)")
    parser.add_argument("--seed", type=int, help="override the workload seed")
    parser.add_argument("--repeats", type=int, help="warm timings per workload (default 5)")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.name):
        parser.error("use a label starting with a letter or digit and containing only letters, digits, ._-")
    if args.name.lower() in ("python", "numba"):
        parser.error("The Stage 4 Python baselines are archived. Use C to benchmark this package.")
    if args.backend is None:
        args.backend = "r" if args.name.lower() == "r" else "package"
    if args.workload is None:
        args.workload = [R_WORKLOAD] if args.backend == "r" else list(DEFAULT_WORKLOADS)
    for case in args.workload:
        if case in CHAIN_CASES and args.chains not in (None, WORKLOADS[case].chains):
            parser.error(f"--chains conflicts with {case}")
    if args.backend == "r" and args.workload != [R_WORKLOAD]:
        parser.error(f"checkAlgoMult.r supports only {R_WORKLOAD}")
    if args.threads < 1 or (args.chains is not None and args.chains < 1):
        parser.error("chains and threads must be positive")
    if args.backend == "r" and (args.chains not in (None, 1) or args.threads != 1):
        parser.error("the R reference supports only one chain and one thread")
    if len(set(args.workload)) != len(args.workload):
        parser.error("each workload may be selected once")
    if args.profile and args.repeats is not None:
        parser.error("--repeats applies only to uninstrumented benchmarks")
    if args.repeats is None:
        args.repeats = 1 if args.profile else 5
    if args.repeats < 1 or (args.iterations is not None and args.iterations < 1):
        parser.error("iterations and repeats must be positive")
    if args.seed is not None and not 0 <= args.seed < 2**31:
        parser.error("seed must fit a nonnegative signed 32-bit integer")
    return args


def metadata(root=ROOT):
    """Record the source revision, hardware and software used for this invocation."""
    def git(*args):
        """Read repository metadata when Git is available."""
        try:
            return subprocess.check_output(["git", *args], cwd=root, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    cpu = platform.processor()
    info = Path("/proc/cpuinfo")
    if info.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in info.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    # A callback can change independently of both the sampler and the input CSV.
    sources = [root / "setup.py", root / "linkage/_sampler.c"]
    for folder in ("linkage", "profiling", "examples"):
        sources.extend(sorted((root / folder).glob("*.py")))
    return {
        "utc": datetime.now(timezone.utc).isoformat(), "commit": git("rev-parse", "HEAD"),
        "source_sha256": {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in sources},
        "git_status": git("status", "--porcelain", "--", ".", ":(exclude)profiling/results"),
        "platform": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "python": platform.python_version(), "numpy": version("numpy"), "numba": version("numba"),
        "environment": {key: os.getenv(key) for key in (*THREADS, "CC", "CFLAGS", "CXXFLAGS")},
        "command": sys.orig_argv,
    }


def measure(config, directory):
    """Launch one isolated worker and collect its measurements.

    Parameters
    ----------
    config : dict
        Workload, backend, mode and repetition count.
    directory : Path
        Temporary input and output directory for this invocation.
    """
    request = directory / "request.json"
    request.write_text(json.dumps(config))
    response = directory / "response.json"
    if config["backend"] == "r":
        command = ["Rscript", "--vanilla", "profiling/check_algo_mult.R"]
    else:
        command = [sys.executable, "-m", "profiling.run_link"]
    subprocess.run([*command, request, response], check=True, cwd=ROOT)
    result = json.loads(response.read_text())
    response.unlink()

    return summarize(config, result)


def summarize(config, result):
    """Include discarded sweeps in the work count. Timing is over all chains."""
    if len(result["runs"]) != config["repeats"]:
        raise ValueError("Incomplete worker response")
    sweeps = config["iterations"] * config["chains"]
    times = [run["total_s"] for run in result["runs"]]
    mid = median(times)
    if len(times) > 1:
        result.update(median_s=mid, mad_s=median(abs(t - mid) for t in times))
    result["ms_per_chain_iteration"] = 1000 * mid / sweeps
    return result


def main():
    """Write one durable JSON record per workload as soon as it finishes."""
    args = arguments()
    # Set limits before importing NumPy or Numba in the data preparation code.
    for key in THREADS:
        os.environ[key] = "1"
    info = metadata()
    mode = "profile" if args.profile else "benchmark"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = ROOT / "profiling" / "results" / args.name / stamp
    output.mkdir(parents=True)
    with TemporaryDirectory() as temp:
        for case in args.workload:
            print(f"{args.name} / {case} / {mode}", flush=True)
            config = prepare(case, Path(temp), args.backend, args.iterations, args.seed)
            if args.chains is not None:
                config["chains"] = args.chains
            config.update(threads=args.threads, backend=args.backend, mode=mode, repeats=args.repeats)
            result = measure(config, Path(temp))
            record = {"name": args.name, "metadata": info, "config": config, **result}
            path = output / f"{mode}-{case}.json"
            path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
            print(f"{result['ms_per_chain_iteration']:.4f} ms/chain iteration   {path}", flush=True)
            if args.backend == "r":
                print(f"Known-link fit (excluded): {result['median_known_link_fit_s']:.3f} s/call")


if __name__ == "__main__":
    main()
