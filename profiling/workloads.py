"""Inputs and sampler settings shared by the timing and diagnostic runs."""

from dataclasses import asdict, dataclass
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
    iterations: int = 10
    chains: int = 1
    seed: int = 1


# The R prototype scores candidate batches and uses model-specific updates.
R_WORKLOAD = "ons-batch-scoring-custom-updates"
SYNTHETIC = "synthetic"
WORKLOADS = {
    "ons-default": Workload(False, False),
    "ons-batch-scoring": Workload(True, False),
    "ons-custom-updates": Workload(False, True),
    R_WORKLOAD: Workload(True, True),
    SYNTHETIC: Workload(False, False, iterations=500, chains=2, seed=7),
}


def prepare(case, directory, backend, iterations=None, seed=None):
    """Prepare one dataset per process batch and describe a single run.

    Parameters
    ----------
    case : str
        Workload identifier in WORKLOADS.
    directory : Path
        Temporary directory shared with the isolated sampling processes.
    backend : str
        Execution mode, one of python, package or r.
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
    if iterations is not None:
        config["iterations"] = iterations
    if seed is not None:
        config["seed"] = seed
    n = config["iterations"]
    config["burn_in"] = n // 5 if case == SYNTHETIC else n // 2
    if case != SYNTHETIC:
        # Record the shared starting values independently of the chain seed.
        config["ons_name_start"] = ONS_NAME_START.copy()

    # Build the similarity matrix with the same preprocessing code even when
    # the sampling process runs with all Numba decorators disabled.
    model = synthetic if case == SYNTHETIC else ons
    inputs = directory / (model.DATA.stem + ".npz")
    if not inputs.exists():
        if case == SYNTHETIC:
            a, b, truth = synthetic.load_data()
            np.savez(inputs, a=a, b=b, truth=truth)
        else:
            data, groups, known, truth, _, _ = ons.load_data()
            np.savez(inputs, *data, groups=groups, known=known, truth=truth)
            if backend == "r":
                # R reads the same double-precision similarities in row order.
                data[0].tofile(directory / "similarity.bin")

    return {
        **config, "case": case, "arrays": inputs.name, "within_group_swaps": False,
        "csv": str(model.DATA.relative_to(Path(__file__).resolve().parents[1])),
        "csv_sha256": sha256(model.DATA.read_bytes()).hexdigest(),
        "inputs_sha256": sha256(inputs.read_bytes()).hexdigest(),
    }
