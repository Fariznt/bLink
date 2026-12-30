"""Generate the linkage datasets, including the held-out answers."""

import csv
from pathlib import Path
import string

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "Gov Orgs ONS.csv"
DATA = HERE / "data"


def read_names(path):
    """Read the institution column of the Windows-encoded ONS export."""
    with path.open(encoding="cp1252", newline="") as source:
        return [row["Institutions"] for row in csv.DictReader(source) if row["Institutions"]]


def _noisy_name(name, rng):
    """Independently substitute or delete letters, with heavier noise on 20% of names."""
    rate = 0.05 if rng.random() < 0.2 else 0.02
    letters = []
    for char, draw in zip(name, rng.random(len(name))):
        if draw < rate:
            continue
        if draw < 2 * rate:
            char = string.ascii_lowercase[rng.integers(26)]
        letters.append(char)
    return "".join(letters)


def write_ons(source, destination):
    """Sample real institution names and simulate grouped employment and noisy reports."""
    rng = np.random.default_rng(1)
    names_b = rng.choice(read_names(source), size=1200, replace=False)
    emp_b = np.rint(rng.gamma(100, 1 / 1.5, size=(1200, 50)))
    emp_b *= rng.random(emp_b.shape) < 0.2

    # Hide the first 40 partners. The remaining 200 links are known during fitting.
    partners = np.concatenate((rng.choice(1000, 40, replace=False), np.arange(1000, 1200)))
    names_a = [_noisy_name(names_b[b], rng) for b in partners]

    # Aggregate the establishments in each company before adding reporting errors.
    groups = rng.integers(120, size=len(partners))
    totals = np.zeros((120, 50))
    np.add.at(totals, groups, emp_b[partners])

    # State reports have 5% false positives and 2% false negatives. One in
    # ten counts receives heavier noise. Copies share one company report.
    present = rng.random(totals.shape) < np.where(totals > 0, 0.98, 0.05)
    scale = np.where(rng.random(totals.shape) < 0.9, 0.05, 0.15)
    noise = rng.normal(1, scale * (totals + 1))
    emp_a = ((totals + np.ceil(noise)) * present)[groups]

    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["file", "row", "name", "group", "known_b", "true_b",
                         *[f"state_{s:02d}" for s in range(1, 51)]])
        for a, b in enumerate(partners):
            known, truth = (-1, b) if a < 40 else (b, -1)
            writer.writerow(["A", a, names_a[a], groups[a], known, truth, *emp_a[a].astype(int)])
        for b, name in enumerate(names_b):
            writer.writerow(["B", b, name, "", "", "", *emp_b[b].astype(int)])


def write_synthetic(destination, n_a=12, n_b=32):
    """Generate noisy A measurements from distinct B records with a shared offset."""
    rng = np.random.default_rng(81)
    b = rng.permutation(n_b) * 6.0
    truth = rng.choice(len(b), size=n_a, replace=False)
    a = b[truth] + rng.normal(0.4, 1, size=len(truth))

    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["file", "row", "value", "true_b"])
        for i, value in enumerate(a):
            writer.writerow(["A", i, value, truth[i]])
        for i, value in enumerate(b):
            writer.writerow(["B", i, value, ""])


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    write_ons(SOURCE, DATA / "gov_orgs_ons.csv")
    write_synthetic(DATA / "synthetic_simple.csv")
    write_synthetic(DATA / "synthetic_large.csv", n_a=256, n_b=1024)
