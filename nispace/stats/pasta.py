"""Parametric spatial correlation test (PaSTA) for NiSpace.

Wraps the ``brain-pasta`` package :cite:`liu2027pasta`: per map, a stable variogram is fit
to the map's spatial autocorrelation; the fitted covariances give Dutilleul's effective
sample size N_eff :cite:`dutilleul1993`, and the correlation is tested against a
t-distribution with N_eff - 2 degrees of freedom. For data that cover both hemispheres, the
test runs in each hemisphere and combines the two (``pasta.pasta_bilateral``), because an
isotropic variogram cannot model the correlation between homotopic regions and the
whole-brain test is then too liberal.

``brain-pasta`` is licensed under the PolyForm Noncommercial License 1.0.0.
"""

import logging
import warnings

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm, rankdata, t as t_dist

from ..utils.utils import hemi_from_labels  # noqa: F401 (public here, for DataFrame users)

lgr = logging.getLogger(__name__)

_HEMI_LEFT = {"l", "left", "lh", "hemi-l"}
_HEMI_RIGHT = {"r", "right", "rh", "hemi-r"}


def _parse_hemi(hemi, n):
    """Hemisphere vector -> array of "L"/"R"/None, length n."""
    if isinstance(hemi, str):
        hemi = [hemi] * n
    hemi = list(hemi)
    if len(hemi) != n:
        raise ValueError(f"'hemi' has {len(hemi)} entries, but the data have {n} parcels.")
    out = np.full(n, None, dtype=object)
    for i, h in enumerate(hemi):
        if h is None or (isinstance(h, float) and np.isnan(h)):
            continue
        if isinstance(h, (bool, np.bool_)):
            raise ValueError("'hemi' must contain 'L'/'R' (or None), not booleans.")
        s = str(h).strip().lower()
        if s in _HEMI_LEFT:
            out[i] = "L"
        elif s in _HEMI_RIGHT:
            out[i] = "R"
        elif s in {"", "none", "nan", "m", "midline", "b", "both", "bilateral"}:
            continue
        else:
            raise ValueError(f"Unknown hemisphere value '{h}'. Use 'L', 'R', or None.")
    return out


def _rank_within(v, groups):
    """Average ranks of v computed separately within each group mask; NaN stays NaN."""
    out = np.full(v.shape, np.nan)
    for g in groups:
        if g.any():
            out[g] = rankdata(v[g])
    return out


def _p_from_z(z, sd, tail):
    if tail == "upper":
        return float(norm.sf(z / sd))
    if tail == "lower":
        return float(norm.cdf(z / sd))
    return float(2 * norm.sf(abs(z) / sd))


def _p_from_t(r, nef, tail):
    df = nef - 2
    if not np.isfinite(df) or df <= 0:
        return np.nan
    t = r * np.sqrt(df / (1 - r ** 2))
    if tail == "upper":
        return float(t_dist.sf(t, df))
    if tail == "lower":
        return float(t_dist.cdf(t, df))
    return float(2 * t_dist.sf(abs(t), df))


def _pasta_one(x, y, coords, hemi_L, hemi_R, bilateral, rank, k, tail, kwargs):
    """PaSTA for one map pair. Never raises: errors are returned as a message."""
    import pasta  # imported in the worker

    out = dict(p=np.nan, r=np.nan, nef=np.nan, nef_hemi=(np.nan, np.nan), status="ok", msg="")
    x = np.asarray(x, dtype=float).copy()
    y = np.asarray(y, dtype=float).copy()
    used = (hemi_L | hemi_R) & np.isfinite(x) & np.isfinite(y)
    x[~used], y[~used] = np.nan, np.nan
    if rank:
        groups = (used & hemi_L, used & hemi_R) if bilateral else (used,)
        x, y = _rank_within(x, groups), _rank_within(y, groups)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if bilateral:
                fit = pasta.pasta_bilateral(x, y, hemi_L, coords, k=k, **kwargs)
                f0, f1 = fit.fit_hemi
                out["nef_hemi"] = (f0.nef, f1.nef)
                if not fit.run_status:
                    out["status"] = "neff"
                    return out
                # combined z and its SD as in pasta_bilateral; two-sided p from the package
                z0, z1 = np.arctanh(f0.rX), np.arctanh(f1.rX)
                w0, w1 = f0.nef - 3, f1.nef - 3
                z = (z0 * w0 + z1 * w1) / (w0 + w1)
                sd = np.sqrt((w0 + w1 + 2 * k * np.sqrt(w0 * w1)) / (w0 + w1) ** 2)
                out["p"] = fit.pef if tail == "two" else _p_from_z(z, sd, tail)
            else:
                fit = pasta.pasta(x, y, coords, **kwargs)
                if not fit.run_status:
                    out["status"] = "neff"
                    out["nef"] = fit.nef
                    return out
                out["p"] = fit.pef if tail == "two" else _p_from_t(fit.rX, fit.nef, tail)
            out["r"], out["nef"] = fit.rX, fit.nef
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
        out["status"], out["msg"] = "error", f"{type(e).__name__}: {e}"
    return out


def _pasta_options():
    """Keyword options of ``pasta.pasta`` that pasta_p(**pasta_kwargs) accepts (``D`` has its
    own parameter)."""
    import inspect
    import pasta
    return {n for n, prm in inspect.signature(pasta.pasta).parameters.items()
            if prm.kind == prm.KEYWORD_ONLY} - {"D"}


def pasta_p(X, Y, coords, hemi=None, method="pearson", k=1.0, p_tails="two", D=None,
            n_proc=1, return_details=False, **pasta_kwargs):
    """
    PaSTA p-values for all pairs of X and Y maps, hemisphere-aware.

    Tests each correlation with PaSTA :cite:`liu2027pasta`: per map, a stable variogram is
    fit (Euclidean, isotropic); the fitted covariances give Dutilleul's effective sample
    size N_eff :cite:`dutilleul1993`, and the correlation is tested with N_eff - 2 degrees
    of freedom. A parametric alternative to spatial null maps.

    If ``hemi`` assigns parcels to both hemispheres, PaSTA runs within each hemisphere and
    the two Fisher-z correlations are combined, weighted by N_eff - 3 (``pasta_bilateral``
    of ``brain-pasta``). The combination assumes correlation ``k`` between the two
    hemispheres' test statistics. A single isotropic variogram cannot model the
    correlation between homotopic regions, so a whole-brain test of bilateral data is too
    liberal and is not offered. If the data cover one hemisphere only (or ``hemi`` is
    None), PaSTA runs once on all parcels.

    Parameters
    ----------
    X, Y : array-like of shape (n_x, n_parcels) and (n_y, n_parcels)
        Maps. NaN parcels are dropped per pair.
    coords : array-like of shape (n_parcels, 3)
        Parcel coordinates (e.g. centroids in mm).
    hemi : array-like of shape (n_parcels,), optional
        ``"L"``/``"R"`` per parcel; None for parcels without a hemisphere (e.g. midline
        structures), which are left out of the test. None (default): all parcels are
        treated as one hemisphere. Only use this for single-hemisphere data.
    method : {"pearson", "spearman"}, default "pearson"
        ``"spearman"`` ranks each map separately within each hemisphere, on the parcels
        valid in both maps, so each hemisphere's test is a Spearman correlation.
    k : float, default 1.0
        Assumed correlation between the two hemispheres' test statistics under the null,
        in [0, 1]. ``k=1`` is valid for any dependence between hemispheres and is
        conservative when the maps are only partly symmetric: the combined test then has
        about the effective sample size of one hemisphere. ``k=0`` treats the
        hemispheres as independent.
    p_tails : {"two", "upper", "lower"}, default "two"
        One-sided p-values come from the combined z (normal) in bilateral mode and from
        the t-distribution with N_eff - 2 df otherwise.
    D : array-like of shape (n_parcels, n_parcels), optional
        Distance matrix to use instead of Euclidean distances between ``coords``.
    n_proc : int, default 1
        Parallel processes over map pairs.
    return_details : bool, default False
        Also return a dict of arrays (n_y, n_x): ``"r"`` (the correlation PaSTA tested;
        in bilateral mode the combined within-hemisphere correlation), ``"nef"``,
        ``"nef_hemi"`` (n_y, n_x, 2; bilateral only), ``"status"`` (``"ok"``, ``"neff"``
        for too small N_eff, or ``"error"``), ``"msg"``, and ``"mode"``.
    **pasta_kwargs
        Passed to ``pasta.pasta`` (e.g. ``qd``, ``nugget``, ``max_nfev``, ``random_state``).

    Returns
    -------
    p : np.ndarray of shape (n_y, n_x)
        NaN where PaSTA could not be computed (N_eff <= 3 in a hemisphere, N_eff <= 2 in
        single-hemisphere mode, or a fitting error).
    details : dict
        Only if ``return_details=True``.

    Notes
    -----
    In bilateral mode, the tested quantity is the combined *within-hemisphere*
    correlation. It ignores differences in mean level between the hemispheres, which the
    whole-brain correlation includes; for strongly lateralized maps the two can differ.
    """
    try:
        import pasta  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("PaSTA requires the 'brain-pasta' package: pip install brain-pasta") from e

    X, Y = np.atleast_2d(np.asarray(X, dtype=float)), np.atleast_2d(np.asarray(Y, dtype=float))
    coords = np.asarray(coords, dtype=float)
    n = X.shape[1]
    if Y.shape[1] != n or coords.shape[0] != n:
        raise ValueError(f"X ({X.shape[1]}), Y ({Y.shape[1]}) and coords ({coords.shape[0]}) "
                         "must have the same number of parcels.")
    if method not in ("pearson", "spearman"):
        raise ValueError(f"method must be 'pearson' or 'spearman', not '{method}'.")
    from ..utils.utils import _check_kwargs
    _check_kwargs(lgr, pasta_kwargs, _pasta_options(), "pasta_p()")
    if p_tails not in ("two", "upper", "lower"):
        raise ValueError(f"p_tails must be 'two', 'upper' or 'lower', not '{p_tails}'.")
    k = float(k)
    if not 0 <= k <= 1:
        raise ValueError(f"k must be in [0, 1], got {k}.")

    if hemi is None:
        hemi_L, hemi_R = np.ones(n, bool), np.zeros(n, bool)
    else:
        h = _parse_hemi(hemi, n)
        hemi_L, hemi_R = h == "L", h == "R"
    bilateral = bool(hemi_L.any() and hemi_R.any())
    if not bilateral:  # one hemisphere: all assigned parcels in the "L" mask
        hemi_L, hemi_R = hemi_L | hemi_R, np.zeros(n, bool)
    if D is not None:
        pasta_kwargs["D"] = np.asarray(D, dtype=float)
    pasta_kwargs.setdefault("n_workers", 1)

    pairs = [(i_y, i_x) for i_y in range(len(Y)) for i_x in range(len(X))]
    res = Parallel(n_jobs=n_proc)(
        delayed(_pasta_one)(X[i_x], Y[i_y], coords, hemi_L, hemi_R, bilateral,
                            method == "spearman", k, p_tails, pasta_kwargs)
        for i_y, i_x in pairs
    )
    shape = (len(Y), len(X))
    p = np.full(shape, np.nan)
    details = dict(r=np.full(shape, np.nan), nef=np.full(shape, np.nan),
                   nef_hemi=np.full(shape + (2,), np.nan),
                   status=np.full(shape, "ok", dtype=object), msg=np.full(shape, "", dtype=object),
                   mode="bilateral" if bilateral else "single")
    for (i_y, i_x), r in zip(pairs, res):
        p[i_y, i_x] = r["p"]
        details["r"][i_y, i_x] = r["r"]
        details["nef"][i_y, i_x] = r["nef"]
        details["nef_hemi"][i_y, i_x] = r["nef_hemi"]
        details["status"][i_y, i_x] = r["status"]
        details["msg"][i_y, i_x] = r["msg"]
    return (p, details) if return_details else p
