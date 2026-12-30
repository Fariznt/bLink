"""Compare two built checkouts on the CPU suite, alternating warm calls."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep

from .benchmark import ROOT, THREADS, metadata, summarize
from .workloads import CACHED_ALL, LARGE, SYNTHETIC, prepare


COMMON = ("ons-default", CACHED_ALL, SYNTHETIC, LARGE)
SINGLE = ("ons-batch-scoring", "ons-cached-batch-scoring", "ons-custom-updates",
          "ons-candidate-restriction")
WORKER = ROOT / "profiling/run_link.py"


def expect(worker, message):
    if worker.stdout.readline().strip() != message:
        raise RuntimeError(f"Expected {message} from {worker.args}")


def paired_calls(roots, config, directory):
    """Warm both builds in separate processes, then time one call at a time."""
    request = directory / "request.json"
    request.write_text(json.dumps(config))
    responses = [directory / "before.json", directory / "after.json"]
    workers = []
    with ExitStack() as stack:
        for root, response in zip(roots, responses):
            # Use one timing driver with each checkout's own engine and phase timers.
            process = stack.enter_context(subprocess.Popen(
                [sys.executable, WORKER, request, response, "--paired"], cwd=root,
                env=dict(os.environ, PYTHONPATH=str(root)),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
            workers.append(process)
            expect(process, "ready")

        for i in range(config["repeats"]):
            for worker in (reversed(workers) if i % 2 else workers):
                # Give the previous call's OpenMP workers time to stop spinning.
                sleep(0.01)
                print(file=worker.stdin, flush=True)
                expect(worker, "done" if i + 1 == config["repeats"] else "ready")
        for worker in workers:
            print(file=worker.stdin, flush=True)
            if worker.wait():
                raise RuntimeError(f"Failed to save results from {worker.args}")

    results = [summarize(config, json.loads(p.read_text())) for p in responses]
    draws = {(r["links_sha256"], r["theta_sha256"], r["tuning_sweeps"])
             for result in results for r in result["runs"]}
    if len(draws) != 1:
        raise ValueError("Draws or tuning differed between calls")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="path to the built earlier checkout")
    parser.add_argument("before", help="earlier result label")
    parser.add_argument("after", help="current result label")
    args = parser.parse_args()
    labels = (args.before, args.after)
    roots = (args.baseline.resolve(), ROOT)
    if roots[0] == ROOT or not (roots[0] / "linkage/_sampler.c").is_file():
        parser.error("provide a separate sampler checkout")
    if args.before == args.after or any(Path(k).name != k or k in ("", "..") for k in labels):
        parser.error("provide two distinct directory names")
    cpus = sorted(os.sched_getaffinity(0))
    siblings = [Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list")
                .read_text().strip() for i in cpus]
    if len(cpus) != 8 or len(set(siblings)) != 8:
        parser.error("use taskset to select one logical CPU on each of eight physical cores")
    for key in THREADS:
        os.environ[key] = "1"
    info = [metadata(root) for root in roots]
    for chains in (1, 4, 8):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        paths = [ROOT / "profiling/results" / name / stamp for name in labels]
        for path in paths:
            path.mkdir(parents=True)
        for case in (COMMON + SINGLE if chains == 1 else COMMON):
            with TemporaryDirectory() as temp:
                directory = Path(temp)
                config = prepare(case, directory, "package")
                config.update(chains=chains, threads=8, backend="package")
                repeats = 60 if case in (CACHED_ALL, SYNTHETIC) else 12
                for mode, count in (("benchmark", repeats), ("profile", 1)):
                    config.update(mode=mode, repeats=count)
                    print(chains, case, mode, count, flush=True)
                    results = paired_calls(roots, config, directory)
                    for i, result in enumerate(results):
                        pairing = dict(labels=labels, stamp=stamp, thread_siblings=siblings,
                                       order="AB then BA", pause_s=0.01,
                                       worker_sha256=info[1]["source_sha256"]["profiling/run_link.py"])
                        record = dict(name=labels[i], metadata=info[i], config=config,
                                      pairing=pairing, **result)
                        target = paths[i] / f"{mode}-{case}.json"
                        target.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
                    if mode == "benchmark":
                        a, b = (r["median_s"] for r in results)
                        print(f"{1000*a:.3f} -> {1000*b:.3f} ms ({a/b:.3f}x)", flush=True)


if __name__ == "__main__":
    main()
