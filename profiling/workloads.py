"""Inputs and sampler settings shared by the timing and diagnostic runs."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path


# Extracted from the original checkAlgoMult.r initialization with set.seed(1)
# using the 200 known links in the ONS benchmark CSV.
ONS_NAME_START = {
    "seed": 1,
    "intercept": 2.296314545208414,
    "precision": 4.918396562407691,
    "p_exact": 0.7206652587112184,
}


@dataclass(frozen=True)
class Workload:
    """A fixed combination of model callbacks, moves and sampling budget."""

    score_row: bool
    update_params: bool
    top_k: int | None = None
    iterations: int = 10
    chains: int = 1
    seed: int = 1
    cached_score_row: bool = False


# The R prototype scores candidate batches and uses model-specific updates.
R_WORKLOAD = "ons-batch-scoring-custom-updates"
SYNTHETIC = "synthetic"
LARGE = "synthetic-large"
CACHED_ALL = "ons-cached-batch-scoring-custom-updates-candidate-restriction"
WORKLOADS = {
    "ons-default": Workload(False, False),
    "ons-batch-scoring": Workload(True, False),
    "ons-custom-updates": Workload(False, True),
    R_WORKLOAD: Workload(True, True),  # gov_orgs_ons_sr_up
    "ons-candidate-restriction": Workload(False, False, top_k=10),  # gov_orgs_ons_restriction
    "ons-batch-scoring-custom-updates-candidate-restriction": Workload(True, True, top_k=10),  # gov_orgs_ons_all
    "ons-cached-batch-scoring": Workload(True, False, cached_score_row=True),
    "ons-cached-batch-scoring-custom-updates": Workload(True, True, cached_score_row=True),
    CACHED_ALL: Workload(True, True, top_k=10, cached_score_row=True),
    LARGE: Workload(False, False, iterations=50, chains=4, seed=7),
    SYNTHETIC: Workload(False, False, iterations=500, chains=2, seed=7),
}

# Keep the standard suite at one run per model configuration. Named multichain
# workloads use the same (case, chains) identifiers as the original JSON runs.
DEFAULT_WORKLOADS = tuple(WORKLOADS)
CHAIN_CASES = {}
for prefix, base in (("ons-default", "ons-default"), ("ons-cached-all", CACHED_ALL)):
    for count in (4, 8):
        name = f"{prefix}-{count}-chains"
        CHAIN_CASES[name] = base
        WORKLOADS[name] = replace(WORKLOADS[base], chains=count)


def prepare(case, directory, backend, iterations=None, seed=None):
    """Prepare one dataset per process batch and describe a single run.

    Parameters
    ----------
    case : str
        Workload identifier in WORKLOADS.
    directory : Path
        Temporary directory shared with the isolated sampling processes.
    backend : str
        Execution mode, package or r.
    iterations, seed : int or None
        Optional overrides for the per-chain length and random seed.

    Returns
    -------
    dict
        JSON-compatible inputs and settings for the worker and results file.
    """
    import numpy as np
    from examples import gov_orgs_ons_model as ons, synthetic_simple as synthetic

    config = asdict(WORKLOADS[case])
    case = CHAIN_CASES.get(case, case)
    if iterations is not None:
        config["iterations"] = iterations
    if seed is not None:
        config["seed"] = seed
    is_synthetic = case in (SYNTHETIC, LARGE)
    n = config["iterations"]
    config["burn_in"] = n // 5 if is_synthetic else n // 2
    if not is_synthetic:
        # Record the shared starting values independently of the chain seed.
        config["ons_name_start"] = ONS_NAME_START.copy()

    # Prepare each dataset once for all workers in this invocation.
    csv = synthetic.DATA if is_synthetic else ons.DATA
    if case == LARGE:
        csv = csv.with_name("synthetic_large.csv")
    inputs = directory / (csv.stem + ".npz")
    if not inputs.exists():
        if is_synthetic:
            a, b, truth = synthetic.load_data(csv)
            np.savez(inputs, a=a, b=b, truth=truth)
        else:
            data, groups, known, truth, names_a, names_b = ons.load_data()
            np.savez(inputs, *data, groups=groups, known=known, truth=truth)
            # Preserve the original archive and hash for comparisons to Stage 6.
            np.savez(directory / "names.npz", a=names_a, b=names_b)
            if backend == "r":
                # R reads the same double-precision similarities in row order.
                data[0].tofile(directory / "similarity.bin")

    return {
        **config, "case": case, "arrays": inputs.name, "within_group_swaps": False,
        "csv": str(csv.relative_to(Path(__file__).resolve().parents[1])),
        "csv_sha256": sha256(csv.read_bytes()).hexdigest(),
        "inputs_sha256": sha256(inputs.read_bytes()).hexdigest(),
    }
