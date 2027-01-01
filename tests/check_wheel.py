"""Run from outside the source checkout, against an installed binary wheel."""

from importlib.metadata import distribution
from pathlib import Path
import sys

import bblink
from bblink import link, distributions, preprocessing
import numpy as np
from numba import njit


dist = distribution("bblink")
assert Path(bblink.__file__).samefile(dist.locate_file("bblink/__init__.py"))
runtime = {"darwin": "libomp", "linux": "libgomp", "win32": "vcomp"}[sys.platform]
assert any(path.name.lower().startswith(runtime) for path in dist.files), dist.files

# Run exactly the example users copy from PyPI.
readme = Path(__file__).resolve().parents[1] / "README.md"
example = readme.read_text(encoding="utf-8").split("```python\n", 1)[1].split("```", 1)[0]
namespace = {}
exec(example, namespace)
assert namespace["matches"].tolist() == [1, 0]


@njit
def loglik(rows, partners, theta, data):
    return distributions.normal_logpdf(data[0][rows[0], partners[0]], theta[0], 1.0)


@njit
def prior(theta):
    return -0.5 * theta[0] ** 2


names = [str(i) for i in range(128)]
scores = preprocessing.token_set_similarity(names[:24], names)
args = dict(loglik=loglik, log_prior=prior, data=(scores,), n_a=24, n_b=128,
            theta0=[0.0], n_iter=8, n_chains=2, seed=123)
serial = link(**args)
parallel = link(**args, n_threads=4)
np.testing.assert_array_equal(serial.links, parallel.links)
np.testing.assert_array_equal(serial.theta, parallel.theta)
print(f"Tested bblink {dist.version} at {bblink.__file__}")
