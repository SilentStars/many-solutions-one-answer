"""Cluster bootstrap, non-inferiority and Holm correction.

Every test asks whether a mean over problems differs from zero, or lies above a
negative margin. Related problems share a cluster and are resampled together.
Intervals are percentile intervals from 2,000 resamples.

The studies were run one after another and their analysis scripts differ in
a few technical choices, which ``results/tests.csv`` records for each test:

* the random-number generator: NumPy's PCG64 or Python's Mersenne Twister;
* the order in which the clusters are numbered: alphabetical, or as stored;
* whether all clusters are drawn together, or those of the problems with two
  and with four solutions separately, which one study did (``strata``);
* the p-value: the share of resampled means at or beyond zero ("percentile"),
  random sign changes of the cluster residuals ("sign-flip"), or simulated
  uniform sampling ("uniform", :func:`uniform_null`).

With these settings and the recorded seeds, the published intervals and p-values
are reproduced from the values in ``results/values``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .metrics import expected_modal_share

RESAMPLES = 2000

# "greater" and "less" test the mean against zero, "two-sided" tests for any
# difference, "non-inferior" tests whether the mean lies above -margin, and
# "equivalent" whether it lies between -margin and margin.
ALTERNATIVES = ("greater", "less", "two-sided", "non-inferior", "equivalent")
METHODS = ("percentile", "sign-flip", "uniform")


@dataclass(frozen=True)
class Estimate:
    """A mean with its bootstrap interval, if there is one, and its p-value."""

    mean: float
    low: float | None
    high: float | None
    p: float
    records: int
    clusters: int


class _Clusters:
    """Values grouped by cluster.

    ``records`` states how many observations each value averages; it is 1
    unless only the mean of a cluster is available. The clusters are numbered
    in alphabetical order, or in the order given if ``as_given`` is set. If
    ``strata`` names a group for each value, every group is resampled alone.
    """

    def __init__(
        self, values: Sequence[float], clusters: Sequence[str], records: Sequence[int] | None, as_given: bool = False,
        strata: Sequence[int] | None = None,
    ):
        records = [1] * len(values) if records is None else list(records)
        if not values or not len(values) == len(clusters) == len(records):
            raise ValueError("values, clusters and records must be non-empty and of equal length")
        self.names = list(dict.fromkeys(map(str, clusters)))
        if not as_given:
            self.names.sort()
        position = {name: i for i, name in enumerate(self.names)}
        self.members: list[list[float]] = [[] for _ in self.names]
        self.sums = np.zeros(len(self.names))
        for value, cluster, count in zip(values, clusters, records):
            index = position[str(cluster)]
            self.members[index].extend([float(value)] * int(count))
            self.sums[index] += float(value) * int(count)
        self.sizes = np.array([len(member) for member in self.members])
        self.total = int(self.sizes.sum())
        group = dict(zip(map(str, clusters), strata, strict=True)) if strata else {}
        self.strata = [
            np.array([position[name] for name in self.names if group[name] == stratum]) for stratum in sorted(set(group.values()))
        ]

    def __len__(self) -> int:
        return len(self.names)

    @property
    def mean(self) -> float:
        return float(np.mean(np.concatenate([np.asarray(m) for m in self.members])))

    def resampled(self, rng: np.random.Generator | random.Random, resamples: int) -> np.ndarray:
        """Means of bootstrap samples of whole clusters."""
        size = len(self)
        if self.strata:
            chosen = np.array([
                np.concatenate([part[rng.integers(0, len(part), size=len(part))] for part in self.strata])
                for _ in range(resamples)
            ])
        elif isinstance(rng, random.Random):
            chosen = np.array([[rng.randrange(size) for _ in range(size)] for _ in range(resamples)])
        else:
            chosen = rng.integers(0, size, size=(resamples, size))
        if self.total == size:  # one record per cluster
            return np.array([member[0] for member in self.members])[chosen].mean(axis=1)
        return self.sums[chosen].sum(axis=1) / self.sizes[chosen].sum(axis=1)

    def sign_flipped(self, rng: np.random.Generator, resamples: int) -> np.ndarray:
        """Means after flipping the sign of each cluster's deviation at random."""
        residuals = np.array([np.sum(np.asarray(member) - self.mean) for member in self.members])
        signs = np.array([rng.choice(np.array([-1.0, 1.0]), size=len(self)) for _ in range(resamples)])
        # Added one by one: shares are multiples of 1/32, so ties with the
        # estimate occur and the order of the additions decides them.
        return np.cumsum(signs * residuals, axis=1)[:, -1] / self.total


def _generator(name: str, seed: int) -> np.random.Generator | random.Random:
    if name == "numpy":
        return np.random.default_rng(seed)
    if name == "python":
        return random.Random(seed)
    raise ValueError(f"unknown generator: {name}")


def _p_value(simulated: np.ndarray, extreme: np.ndarray) -> float:
    return (int(np.count_nonzero(extreme)) + 1) / (len(simulated) + 1)


def cluster_bootstrap(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    seed: int,
    records: Sequence[int] | None = None,
    alternative: str = "greater",
    margin: float | None = None,
    level: float = 0.95,
    method: str = "percentile",
    generator: str = "numpy",
    as_given: bool = False,
    strata: Sequence[int] | None = None,
    resamples: int = RESAMPLES,
) -> Estimate:
    """Mean over all records, its percentile interval at ``level`` and p-value."""
    data = _Clusters(values, clusters, records, as_given, strata)
    rng = _generator(generator, seed)
    means = data.resampled(rng, resamples)
    mean = data.mean
    if alternative not in ALTERNATIVES:
        raise ValueError(f"unknown alternative: {alternative}")
    if alternative in ("non-inferior", "equivalent"):
        if margin is None:
            raise ValueError(f"the alternative {alternative!r} needs a margin")
        p = _p_value(means, means <= -margin)
        if alternative == "equivalent":
            p = max(p, _p_value(means, means >= margin))
    elif method == "percentile":
        # For the two-sided test the resampled means are centred on the estimate.
        p = _p_value(means, {
            "greater": means <= 0,
            "less": means >= 0,
            "two-sided": np.abs(means - mean) >= abs(mean),
        }[alternative])
    elif method == "sign-flip":
        flipped = data.sign_flipped(rng, resamples)
        p = _p_value(flipped, {
            "greater": flipped >= mean,
            "less": flipped <= mean,
            "two-sided": np.abs(flipped) >= abs(mean),
        }[alternative])
    else:
        raise ValueError(f"unknown method: {method}")
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return Estimate(mean, float(low), float(high), p, data.total, len(data))


def uniform_null(excess: float, valid: Sequence[int], solutions: Sequence[int], *, seed: int, resamples: int = RESAMPLES) -> float:
    """P-value of a mean excess modal share under uniform sampling.

    ``valid[i]`` answers are drawn uniformly from the ``solutions[i]`` solutions
    of problem i, and the mean excess over problems is compared with ``excess``.
    """
    rng = np.random.default_rng(seed)
    expected = [expected_modal_share(n, b) for n, b in zip(valid, solutions)]
    simulated = np.empty(resamples)
    for i in range(resamples):
        draws = [rng.multinomial(n, [1.0 / b] * b).max() / n for n, b in zip(valid, solutions)]
        simulated[i] = np.mean([share - mean for share, mean in zip(draws, expected)])
    return _p_value(simulated, simulated >= excess)


def permuted_agreement(first: Sequence[Hashable], second: Sequence[Hashable], *, seed: int, resamples: int = RESAMPLES) -> Estimate:
    """How often two lists agree, against the agreement after shuffling the second one. There is no interval."""
    names = {name: number for number, name in enumerate(dict.fromkeys((*first, *second)))}
    one, other = (np.array([names[name] for name in found]) for found in (first, second))
    rng = np.random.default_rng(seed)
    observed = float(np.mean(one == other))
    shuffled = np.array([np.mean(one == rng.permutation(other)) for _ in range(resamples)])
    return Estimate(observed, None, None, _p_value(shuffled, shuffled >= observed), len(first), len(first))


def ratio_difference(
    new: Sequence[tuple[float, float]], old: Sequence[tuple[float, float]], clusters: Sequence[str],
    *, seed: int, level: float = 0.95, resamples: int = RESAMPLES,
) -> Estimate:
    """Difference of two ratios, each of a sum over problems to another one, with whole clusters resampled.

    ``new`` and ``old`` have a numerator and a denominator for each problem. The test is two-sided.
    """
    names = sorted(set(clusters))
    sums = np.zeros((len(names), 4))
    for (a, b), (c, d), cluster in zip(new, old, clusters, strict=True):
        sums[names.index(cluster)] += (a, b, c, d)

    def difference(totals: np.ndarray) -> np.ndarray:
        return totals[..., 0] / totals[..., 1] - totals[..., 2] / totals[..., 3]

    estimate = float(difference(sums.sum(axis=0)))
    chosen = np.random.default_rng(seed).integers(0, len(names), size=(resamples, len(names)))
    totals = sums[chosen].sum(axis=1)
    found = difference(totals[(totals[:, 1] != 0) & (totals[:, 3] != 0)])
    low, high = np.quantile(found, [(1 - level) / 2, (1 + level) / 2])
    p = _p_value(found, np.abs(found - estimate) >= abs(estimate))
    return Estimate(estimate, float(low), float(high), p, len(clusters), len(names))


def holm(p_values: Mapping[str, float | None], family_size: int | None = None) -> dict[str, float | None]:
    """Holm-adjusted p-values.

    ``family_size`` is the number of tests planned for the family. Tests that
    could not be computed stay undefined but still count towards the family.
    """
    defined = sorted((p, name) for name, p in p_values.items() if p is not None and math.isfinite(p))
    size = len(p_values) if family_size is None else family_size
    adjusted: dict[str, float | None] = {name: None for name in p_values}
    running = 0.0
    for index, (p, name) in enumerate(defined):
        running = max(running, min(1.0, (size - index) * p))
        adjusted[name] = running
    return adjusted
