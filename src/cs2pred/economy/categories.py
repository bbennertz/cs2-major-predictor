"""Buy categorisers: map team equipment value (optionally money) to a small ordered category index.

Contract (see CONTRACTS.md, "Buy categories"):
  * ``.categories``: list[str], K <= 5, ordered poor -> rich (index 0..K-1)
  * ``.assign(equip_value, money_start=None) -> int`` (array in -> int array out)
  * ``.assign_many(equip_value, money_start=None, side=None) -> np.ndarray[int]``

Every categoriser works with equipment value only (1D); money is an optional extra.
All categorisers are JSON-persistable via :func:`save_categorizer` / :func:`load_categorizer`.

For 1D categorisers the mapping is a step function defined by sorted ``cuts`` (monotone by
construction: more equipment never yields a poorer category).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

__all__ = [
    "BuyCategorizer", "HLTVBands", "QuantileBins", "KDEValleys", "GMMCategories",
    "save_categorizer", "load_categorizer", "default_names",
]

_NAMES = {
    1: ["all"],
    2: ["eco", "full"],
    3: ["eco", "force", "full"],
    4: ["eco", "force", "buy", "full"],
    5: ["eco", "semi_eco", "force", "semi_buy", "full"],
}
_BIN = 250.0  # equipment grid step (dollars) for the binned KDE; equip values are multiples of 50


def default_names(k: int) -> list[str]:
    return list(_NAMES[k])


def _as_float(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


class BuyCategorizer:
    """Base class. 1D step-function categorisers only need ``self.cuts`` (and per-side ``side_cuts``)."""

    kind = "base"
    categories: list[str]
    cuts: list[float]
    side_cuts: dict[str, list[float]] | None = None

    @property
    def K(self) -> int:
        return len(self.categories)

    # ---- interface -----------------------------------------------------------------
    def assign_many(self, equip_value, money_start=None, side=None) -> np.ndarray:
        x = _as_float(equip_value)
        if self.side_cuts is not None and side is not None:
            side = np.asarray(side)
            side = np.broadcast_to(side, x.shape)
            out = np.empty(x.shape, dtype=np.int64)
            done = np.zeros(x.shape, dtype=bool)
            for s, cuts in self.side_cuts.items():
                m = side == s
                out[m] = np.searchsorted(np.asarray(cuts), x[m], side="right")
                done |= m
            if not done.all():  # unknown side label -> pooled cuts
                out[~done] = np.searchsorted(np.asarray(self.cuts), x[~done], side="right")
            return out
        return np.searchsorted(np.asarray(self.cuts, dtype=float), x, side="right").astype(np.int64)

    def assign(self, equip_value, money_start=None, side=None):
        out = self.assign_many(equip_value, money_start, side)
        return int(out) if np.ndim(equip_value) == 0 else out

    # ---- persistence ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"kind": self.kind, "categories": list(self.categories), "cuts": [float(c) for c in self.cuts],
                "side_cuts": None if self.side_cuts is None else
                {k: [float(c) for c in v] for k, v in self.side_cuts.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "BuyCategorizer":
        obj = cls.__new__(cls)
        obj.categories = list(d["categories"])
        obj.cuts = list(d["cuts"])
        obj.side_cuts = d.get("side_cuts")
        return obj

    def save(self, path) -> None:
        save_categorizer(self, path)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(K={self.K}, cuts={[round(c) for c in self.cuts]})"


# ------------------------------------------------------------------------------------
class HLTVBands(BuyCategorizer):
    """HLTV buy bands on team equipment value: eco <5k, semi_eco 5-10k, semi_buy 10-20k, full >=20k."""

    kind = "hltv"

    def __init__(self, cuts: Sequence[float] = (5000, 10000, 20000)):
        self.cuts = list(map(float, cuts))
        self.categories = ["eco", "semi_eco", "semi_buy", "full"] if len(cuts) == 3 else default_names(len(cuts) + 1)
        self.side_cuts = None


# ------------------------------------------------------------------------------------
class QuantileBins(BuyCategorizer):
    """Baseline: equal-mass bins of equipment value (K-1 quantiles)."""

    kind = "quantile"

    def __init__(self, k: int = 4):
        self.k = int(k)
        self.categories = default_names(self.k)
        self.cuts = []
        self.side_cuts = None

    def fit(self, equip_value, side=None) -> "QuantileBins":
        x = _as_float(equip_value)
        self.cuts = [float(c) for c in np.quantile(x, np.linspace(0, 1, self.k + 1)[1:-1])]
        return self

    def to_dict(self):
        d = super().to_dict()
        d["k"] = self.k
        return d

    @classmethod
    def from_dict(cls, d):
        obj = super().from_dict(d)
        obj.k = d.get("k", len(d["categories"]))
        return obj


# ------------------------------------------------------------------------------------
def _binned_kde(x: np.ndarray, bw: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(0, hi + _BIN, _BIN)
    counts, _ = np.histogram(x, bins=edges)
    grid = 0.5 * (edges[:-1] + edges[1:])
    dens = gaussian_filter1d(counts.astype(float), sigma=bw / _BIN, mode="nearest")
    return grid, dens / max(dens.sum() * _BIN, 1e-12)


def _valleys(grid: np.ndarray, dens: np.ndarray, min_depth: float, min_gap: float = 2000.0) -> list[tuple[float, float]]:
    """Interior local minima with depth = min(left peak, right peak) - valley, relative to max density.
    Returns [(x, depth)] sorted by x."""
    out = []
    peak = dens.max()
    idx = np.where((dens[1:-1] < dens[:-2]) & (dens[1:-1] <= dens[2:]))[0] + 1
    for i in idx:
        left, right = dens[:i].max(), dens[i + 1:].max()
        depth = (min(left, right) - dens[i]) / peak
        if depth >= min_depth:
            out.append((float(grid[i]), float(depth)))
    kept: list[tuple[float, float]] = []  # greedy: deepest first, drop valleys closer than min_gap to a kept one
    for x, dp in sorted(out, key=lambda t: -t[1]):
        if all(abs(x - k) >= min_gap for k, _ in kept):
            kept.append((x, dp))
    return sorted(kept)


class KDEValleys(BuyCategorizer):
    """Cut points at the valleys (local minima) of the KDE of equipment value.

    Parameters
    ----------
    max_k : cap on number of categories (<=5).
    n_categories : if given, search the bandwidth (large -> small) until >= n_categories-1 valleys
        exist and keep the deepest ones; otherwise use ``bw_scale * Silverman`` bandwidth.
    bw_scale : multiplier on Silverman's rule (default 0.5: Silverman oversmooths multimodal data).
    min_depth : minimum relative valley depth to count as a valley (noise guard).
    per_side : fit separate cut points for ct and t (needs ``side`` in fit and assign; pooled otherwise).
    """

    kind = "kde"

    def __init__(self, max_k: int = 5, n_categories: int | None = None, bw_scale: float = 0.5,
                 min_depth: float = 0.02, per_side: bool = False):
        self.max_k = min(int(max_k), 5)
        self.n_categories = n_categories
        self.bw_scale = bw_scale
        self.min_depth = min_depth
        self.per_side = per_side
        self.cuts, self.side_cuts, self.categories, self.bandwidth = [], None, ["all"], None

    def _cuts_for(self, x: np.ndarray) -> tuple[list[float], float]:
        x = x[np.isfinite(x)]
        hi = float(np.ceil((x.max() + 3 * _BIN) / _BIN) * _BIN)
        sil = 0.9 * min(x.std(), (np.subtract(*np.percentile(x, [75, 25]))) / 1.34) * len(x) ** -0.2
        target = None if self.n_categories is None else min(self.n_categories, self.max_k)
        if target is None:
            bw = max(self.bw_scale * sil, _BIN)
            v = _valleys(*_binned_kde(x, bw, hi), self.min_depth)
        else:
            bw, v = None, []
            for bw in np.geomspace(2.0 * sil, 0.15 * sil, 40):
                bw = max(float(bw), _BIN * 0.6)
                v = _valleys(*_binned_kde(x, bw, hi), self.min_depth)
                if len(v) >= target - 1:
                    break
        if len(v) > self.max_k - 1 or (target and len(v) > target - 1):
            keep = (target or self.max_k) - 1
            v = sorted(sorted(v, key=lambda t: -t[1])[:keep])
        return [c for c, _ in v], float(bw)

    def fit(self, equip_value, side=None) -> "KDEValleys":
        x = _as_float(equip_value)
        self.cuts, self.bandwidth = self._cuts_for(x)
        if self.per_side and side is not None:
            side = np.asarray(side)
            self.side_cuts = {s: self._cuts_for(x[side == s])[0] for s in np.unique(side)}
            k = max(len(c) for c in self.side_cuts.values()) + 1
            # per-side K may differ; pad by splitting nothing - enforce common K by truncating to min
            kmin = min(len(c) for c in self.side_cuts.values()) + 1
            self.side_cuts = {s: c[:kmin - 1] if len(c) >= kmin else c for s, c in self.side_cuts.items()}
            self.cuts = self.cuts[:kmin - 1] if len(self.cuts) >= kmin else self.cuts
            self.categories = default_names(kmin if kmin <= 5 else 5)
        else:
            self.categories = default_names(len(self.cuts) + 1)
        return self

    def to_dict(self):
        d = super().to_dict()
        d.update(max_k=self.max_k, n_categories=self.n_categories, bw_scale=self.bw_scale,
                 min_depth=self.min_depth, per_side=self.per_side, bandwidth=self.bandwidth)
        return d

    @classmethod
    def from_dict(cls, d):
        obj = super().from_dict(d)
        for k in ("max_k", "n_categories", "bw_scale", "min_depth", "per_side", "bandwidth"):
            setattr(obj, k, d.get(k))
        return obj


# ------------------------------------------------------------------------------------
def _log_gauss(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    diff = X - mean
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, diff.T)
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)


class GMMCategories(BuyCategorizer):
    """Gaussian mixture on equipment value (``dim=1``) or (equipment, money_start) (``dim=2``), in $k.

    Components ordered poor -> rich by mean equipment. 1D assignment uses cut points at the weighted-density
    crossings between consecutive components (monotone by construction; plain argmax-posterior is not
    monotone when variances differ). 2D with ``money_start`` uses the argmax posterior of the 2D model;
    without money it falls back to the 1D marginal of the 2D model (so it always works on HLTV data).
    """

    kind = "gmm"
    _SCALE = 1000.0

    def __init__(self, n_components: int = 4, dim: int = 1, random_state: int = 0, n_init: int = 3):
        if not 2 <= n_components <= 5:
            raise ValueError("n_components must be in 2..5")
        self.n_components, self.dim, self.random_state, self.n_init = n_components, dim, random_state, n_init
        self.categories = default_names(n_components)
        self.weights = self.means = self.covs = None
        self.cuts, self.side_cuts = [], None

    # fitted parameter helpers
    def _marginal(self):
        return self.weights, self.means[:, :1], self.covs[:, :1, :1]

    def _compute_cuts(self) -> list[float]:
        w, mu, cov = self._marginal()
        mu, sd = mu[:, 0], np.sqrt(cov[:, 0, 0])
        cuts = []
        for j in range(len(w) - 1):
            lo, hi = mu[j], mu[j + 1]
            xs = np.linspace(lo, hi, 2001)
            f = (np.log(w[j]) - np.log(sd[j]) - 0.5 * ((xs - mu[j]) / sd[j]) ** 2) - \
                (np.log(w[j + 1]) - np.log(sd[j + 1]) - 0.5 * ((xs - mu[j + 1]) / sd[j + 1]) ** 2)
            sign = np.where(f[:-1] * f[1:] <= 0)[0]
            cuts.append(float(xs[sign[0]] if len(sign) else 0.5 * (lo + hi)) * self._SCALE)
        for j in range(1, len(cuts)):  # enforce sorted
            cuts[j] = max(cuts[j], cuts[j - 1])
        return cuts

    def fit(self, equip_value, money_start=None, side=None) -> "GMMCategories":
        from sklearn.mixture import GaussianMixture

        x = _as_float(equip_value) / self._SCALE
        if self.dim == 2:
            if money_start is None:
                raise ValueError("dim=2 requires money_start to fit")
            X = np.column_stack([x, _as_float(money_start) / self._SCALE])
        else:
            X = x[:, None]
        ok = np.isfinite(X).all(1)
        gm = GaussianMixture(self.n_components, covariance_type="full", random_state=self.random_state,
                             n_init=self.n_init, reg_covar=1e-4).fit(X[ok])
        order = np.argsort(gm.means_[:, 0])
        self.weights, self.means, self.covs = gm.weights_[order], gm.means_[order], gm.covariances_[order]
        self.cuts = self._compute_cuts()
        return self

    def posterior(self, equip_value, money_start=None) -> np.ndarray:
        x = _as_float(equip_value).reshape(-1) / self._SCALE
        if self.dim == 2 and money_start is not None:
            X = np.column_stack([x, _as_float(money_start).reshape(-1) / self._SCALE])
            w, mu, cov = self.weights, self.means, self.covs
        else:
            X = x[:, None]
            w, mu, cov = self._marginal()
        ll = np.column_stack([np.log(w[j]) + _log_gauss(X, mu[j], cov[j]) for j in range(len(w))])
        ll -= ll.max(1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(1, keepdims=True)

    def assign_many(self, equip_value, money_start=None, side=None) -> np.ndarray:
        if self.dim == 2 and money_start is not None:
            shape = np.shape(equip_value)
            return self.posterior(equip_value, money_start).argmax(1).reshape(shape).astype(np.int64)
        return super().assign_many(equip_value, None, None)

    def to_dict(self):
        d = super().to_dict()
        d.update(n_components=self.n_components, dim=self.dim, weights=self.weights.tolist(),
                 means=self.means.tolist(), covs=self.covs.tolist(), scale=self._SCALE)
        return d

    @classmethod
    def from_dict(cls, d):
        obj = super().from_dict(d)
        obj.n_components, obj.dim = d["n_components"], d["dim"]
        obj.random_state, obj.n_init = 0, 3
        obj.weights, obj.means, obj.covs = (np.array(d[k]) for k in ("weights", "means", "covs"))
        return obj

    def __repr__(self):
        return f"GMMCategories(K={self.K}, dim={self.dim}, cuts={[round(c) for c in self.cuts]})"


# ------------------------------------------------------------------------------------
_REGISTRY = {c.kind: c for c in (HLTVBands, QuantileBins, KDEValleys, GMMCategories)}


def save_categorizer(cat: BuyCategorizer, path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cat.to_dict(), indent=1), encoding="utf-8")


def load_categorizer(path) -> BuyCategorizer:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return _REGISTRY[d["kind"]].from_dict(d)
