import copy
import os
import re
import warnings
from typing import List, Union, Sequence, Literal, Dict, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from .utils.utils import tqdm

import logging
lgr = logging.getLogger(__name__)
from .io import parcellate_data, to_pickle, from_pickle, _unspecified_parc_space
from .core.parcellation import Parcellation
from .core.axes import (build_axes, is_axis_name, resolve_axis_names, _did_you_mean,
                        _valid_names_msg)
from .core.reduce_x import _reduce_dimensions
from .core.transform_y import (_dummy_code_groups, _num_code_subjects, _get_transform_fun,
                               _group_levels, _resolve_group_labels, _parse_transform_formula,
                               _describe_transform, _normalize_formula)
from .core.colocalize import (_get_colocalize_fun, _sort_colocs, _get_coloc_stats, _rank_regress,
                              _check_coloc_method, _check_coloc_kwargs, _coloc_options,
                              _xsea_aggregate, _check_predictor_count, _DOMINANCE_MAX_PREDICTORS_DEFAULT)
from .core.correlate_within_region import correlate_within_region_core, _CWR_METHODS
from .core.permute import (_get_null_maps, _get_exact_p_values, _get_correct_mc_method,
                               _is_empirical_mc, _parse_kminp, _MAXT_SCALE_RATIO_WARN,
                               _resolve_permute_combo,
                               _resolve_permute_mode_settings, _null_maps_cache_hit,
                               _null_maps_n_perm,
                               _resolve_maps_batch_size, _iter_null_map_batches,
                               _report_p_floor, _null_options, _PERMUTE_MAPS_OPTIONS,
                               _flat_maps_options)
from .core.nullmaps import NullMaps, _NULLMAPS_WARN_BYTES
from .core.group_nulls import (_hash_arrays, _between_steps_hash, _FreedmanLane,
                               generate_group_nulls)
from .core.plot import (_plot_categorical, _plot_correlation, _plot_correlation_lines, _plot_heatmap,
                        _clean_map_labels, _set_size_labels, _LINE_LABEL_MAX_MAPS,
                        _HEATMAP_PLOT_KEYS, _NULL_STYLES, _PLANNED_PLOT_KINDS)
from .core.constants import _COLOC_METHODS, _SPACE_DEFAULT_VOL, _COLOC_METHODS_UNIVARIATE
from .datasets import fetch_parcellation, _check_parcellation
from .nulls import get_distance_matrix, _SPIN_METHODS, _DISTMAT_FREE_METHODS, _parse_null_method, _null_method_options
from .stats.coloc import beta, elasticnet, lasso, mlr, pearson, rank2d, ridge
from .stats.misc import (mc_correction, residuals_nan, zscore_df, permute_groups,
                          compute_meff, meff_sidak_correction,
                          maxT_correction, step_maxT_correction,
                          minP_correction, step_minP_correction, kminP_correction,
                          _family_scale_ratio,
                          _null_stats_to_array,
                          null_to_p, rho_to_z, z_to_rho, _augmented_column_p)
from .stats.effectsize import rzscore_nan, zscore_nan
from .stats.pasta import pasta_p, _pasta_options, _parse_hemi as _parse_pasta_hemi
from .cv import _get_dist_dep_splits, _get_rand_splits
from .plotting import nice_stats_labels, brainplot, _p_label, _z_regression_label
from .utils.utils import (set_log, _resolve_renamed, _check_kwargs, _align_parcel_columns, _has_positional_columns, _signature_names, _quiet, _verbose_scope, fill_nan, _get_df_string, _lower_strip_ws,
                          hemi_from_labels,
                          mean_by_set_df, print_arg_pairs,
                          _parse_df_string, _parse_bool, dedupe_rows,
                          _null_label, _strip_null_field)


def _maps_null_label(null_method, null_maps=None):
    """Key label of the maps null method of a permute() call: the canonical method name
    ("spin" -> "cornblath", a cx/sc tuple -> "cx+sc"), or for user-provided null maps their
    NullMaps.null_method, else "custom"."""
    if null_maps is not None:
        return _null_label(getattr(null_maps, "null_method", None) or "custom")
    if null_method is None:
        return None
    try:
        cx, sc = _parse_null_method(null_method)
        return _null_label(cx if sc is None else (cx, sc))
    except Exception:  # noqa: BLE001 -- unknown names are labelled as given
        return _null_label(null_method)


class _NoNullDistributionError(ValueError):
    """Raised when a null distribution is required but the result comes from a parametric
    test without one (PaSTA, maps_method="pasta")."""


_PASTA_NO_NULLS = (
    "PaSTA (maps_method='pasta') is a parametric test and produces no null distribution, "
    "so null-normalized colocalizations (z-scores) are not available for its results. Use "
    "the colocalizations and PaSTA's p-values, or normalize results of a null-map method "
    "(e.g. maps_method='moran')."
)


def _cwr_null_p(obs, null):
    """Two-tailed empirical p per column on |rho|, augmented convention (as null_to_p,
    stats/misc.py): p = (1 + #{|null| >= |obs|}) / (1 + n_valid_null), never 0.
    NaN null values are dropped from their column's reference. Used for
    correlate_within_region()'s raw per-parcel p; get_within_region_correlations()'s
    maxT/step_maxT correction uses the same convention, so 'corrected p >= raw p'
    holds by construction.

    A NaN obs (e.g. a parcel/subject that was entirely missing, so rho itself is
    undefined) must produce a NaN p, not a fake "significant" one: `NaN >= x` is
    always False in numpy, so the naive fraction would silently evaluate to 0.0
    and get floor-clipped to `1/n_perm` -- an artificially tiny "significant"
    p-value for a statistic that was never computed. Guarded explicitly here."""
    with np.errstate(invalid="ignore"):
        count = (np.abs(null) >= np.abs(obs)[np.newaxis, :]).sum(axis=0)
    n_rep = 1 + (~np.isnan(null)).sum(axis=0)
    p = (1 + count) / n_rep
    return np.where(np.isnan(obs), np.nan, p)


_CWR_OMNIBUS_STATS = ("rho", "absrho", "rho2")

# thresholds for the "you're permuting the much larger side" efficiency nudge in
# permute() -- null-map cost scales with the PERMUTED side's row count, not the
# other side's, so e.g. permuting 12000 X genes while Y has 3 maps is far more
# expensive than permuting Y instead (a spatial null only needs to preserve the
# permuted side's own autocorrelation structure, so either side is a legitimate
# choice for a plain pairwise spatial correlation test). Only fires for a large,
# practically-meaningful imbalance -- not every case where one side has a few more
# maps than the other.
_MAPS_IMBALANCE_WARN_MIN_ROWS = 100
_MAPS_IMBALANCE_WARN_RATIO = 5


def _cwr_omnibus_aggregate(rho, omnibus_stat, already_z=False):
    """Aggregate per-parcel rho (last axis) into one number per row: signed mean
    ("rho"), mean absolute value ("absrho"), or mean squared value ("rho2").
    Applied identically to the observed per-parcel rho (1D) and to each
    permutation's per-parcel null (2D, (n_perm, n_parcels)) so the two are
    directly comparable via _cwr_null_p -- for "absrho"/"rho2" that two-tailed
    |.| comparison collapses to a one-tailed test since both are already >= 0.

    Uses nanmean, not mean: a single entirely-missing parcel (rho == NaN for
    that parcel, in every permutation too) should be excluded from the average,
    not silently NaN out the whole omnibus statistic over one bad parcel.

    already_z : bool, default False
        Whether `rho` is already Fisher-z (correlate_within_region()'s own
        r_to_z, default True as of the same convention colocalize() uses).
        Normalized back to raw rho first (z_to_rho) so every branch below
        always works from a known, consistent scale regardless of the
        caller's r_to_z choice -- "absrho"/"rho2" must operate on the actual
        correlation coefficient (|rho|/rho**2), not |z|/z**2, which would be
        a different, not-directly-meaningful quantity.

    "rho" never averages raw (bounded, non-additive) correlation coefficients
    directly -- each parcel's rho is Fisher-z-transformed first, averaged on
    that scale, then converted back to a correlation for interpretability
    (standard meta-analytic combination; raw-r averaging is downward-biased in
    magnitude, worse for parcels with larger |rho|). Applying the same
    (monotonic, odd) round-trip to both the observed statistic and every null
    draw leaves the permutation p-value from `_cwr_null_p` unchanged either
    way -- this only fixes what the reported "rho" number itself means."""
    if already_z:
        rho = z_to_rho(rho)
    with np.errstate(invalid="ignore"):
        if omnibus_stat == "rho":
            return z_to_rho(np.nanmean(rho_to_z(rho), axis=-1))
        elif omnibus_stat == "absrho":
            return np.nanmean(np.abs(rho), axis=-1)
        elif omnibus_stat == "rho2":
            return np.nanmean(rho ** 2, axis=-1)
    if omnibus_stat not in _CWR_OMNIBUS_STATS:
        lgr.critical_raise(
            f"'omnibus_stat' must be one of {_CWR_OMNIBUS_STATS}, got '{omnibus_stat}'.",
            ValueError
        )


_CBAR_LABELS_Y = {
    "cohen": "Cohen's d", "pairedcohen": "Paired Cohen's d", "hedges": "Hedges' g",
    "zscore": "Z score", "rzscore": "Robust z score", "prc": "Percent change",
    "logfc": "Log fold change", "centile": "Centile", "elemdiff": "Difference",
    "meandiff": "Mean difference", "mean": "Mean", "median": "Median", "std": "SD",
    "var": "Variance",
}
_CBAR_LABELS_X = {"pca": "PCA score", "ica": "ICA score", "fa": "Factor score"}


def _auto_colorbar_label(data, Y_transform, X_reduction):
    """plot_brain(colorbar_label="auto"): a label only where the plotted values' meaning is known
    (a known Y transform or X reduction), else "" (raw Y/X, DataFrames, unknown transforms)."""
    if not isinstance(data, str):
        return ""
    if data.upper() == "Y" and isinstance(Y_transform, str):
        m = re.match(r"\s*(\w+)\s*\(", Y_transform)
        return _CBAR_LABELS_Y.get(m.group(1).lower(), "") if m else ""
    if data.upper() == "X" and isinstance(X_reduction, str):
        return _CBAR_LABELS_X.get(X_reduction.lower(), "")
    return ""


def _match_maps(index, queries):
    """Return sorted unique integer positions in *index* matching any of *queries*.

    Matching priority:
    1. Exact equality with the index value
    2. For tuple index values: exact element match or partial string match on any element
    3. For scalar index values: exact or partial string match
    """
    if isinstance(queries, (str, int)):
        queries = [queries]
    keep = []
    for i, val in enumerate(index):
        for q in queries:
            q_str = str(q)
            if q == val:
                keep.append(i)
                break
            if isinstance(val, tuple):
                parts = [str(v) for v in val]
                if q in val or any(q_str == p or q_str in p for p in parts):
                    keep.append(i)
                    break
            else:
                s = str(val)
                if q_str == s or q_str in s:
                    keep.append(i)
                    break
    return sorted(set(keep))


def _x_set_map_keys(X):
    """Index frame of a set-indexed X and the per-row map key (index without the
    ``"set"``/``"weight"`` levels); ``(None, None)`` if there is no map level."""
    idx = X.index.to_frame(index=False)
    map_cols = [c for c in idx.columns if c not in ("set", "weight")]
    if not map_cols:
        return None, None
    keys = idx[map_cols].apply(tuple, axis=1) if len(map_cols) > 1 else idx[map_cols[0]]
    return idx, keys


def _maps_in_several_sets(X):
    """Maps of a set-indexed X that belong to more than one set (pd.Series: map -> n sets)."""
    if not isinstance(X, pd.DataFrame) or "set" not in X.index.names:
        return pd.Series(dtype=int)
    idx, keys = _x_set_map_keys(X)
    if idx is None:
        return pd.Series(dtype=int)
    n_sets = (pd.DataFrame({"set": idx["set"].to_numpy(), "key": list(keys)})
              .groupby("key", sort=False)["set"].nunique())
    return n_sets[n_sets > 1]


def _warn_maps_in_several_sets(X, where):
    """Warn once per call when an analysis that treats X rows as individual maps gets a
    set-indexed X whose sets overlap (repeated maps)."""
    multi = _maps_in_several_sets(X)
    if len(multi):
        lgr.warning(f"{where}: {len(multi)} map(s) belong to several sets of X "
                    f"(e.g. {list(multi.index[:3])}) and enter this analysis once per set "
                    "membership -- repeated results, double weight, larger multiple-comparison "
                    "family. Fine for set enrichment (xsea=True); otherwise use a collection "
                    "without sets.")


def _check_x_set_duplicates(X):
    """Duplicate handling for set-indexed X (a ``"set"`` index level), run at fit.

    A map may belong to several sets (expected for set enrichment), but not twice to the
    same set -- that would count it twice in the set score. Within-set duplicates
    (same set and map label) are dropped with a warning, keeping the first entry. Maps
    in several sets are only reported (info); analyses that treat X rows as individual
    maps (colocalize without xsea, reduce_x without mean_by_set) warn at call time.
    Map identity is the index without the ``"set"``/``"weight"`` levels. Returns X.
    """
    idx, keys = _x_set_map_keys(X)
    if idx is None:
        return X
    within = pd.Series(list(zip(idx["set"], keys))).duplicated(keep="first").to_numpy()
    if within.any():
        examples = [f"{s}: {m}" for s, m in zip(idx["set"][within], keys[within])][:3]
        lgr.warning(f"{int(within.sum())} map(s) occur more than once within the same set and "
                    f"were dropped (first entry kept), e.g. {examples}. A map may belong to "
                    "several sets, but only once per set.")
        X = X.loc[~within]
    multi = _maps_in_several_sets(X)
    if len(multi):
        lgr.info(f"{len(multi)} map(s) belong to several sets, e.g. {list(multi.index[:3])} "
                 "-- fine for set enrichment (xsea=True).")
    return X


def _resolve_per_role(value, role, default="auto"):
    """Resolve a background_value spec (scalar/False/dict) for one X/Y/Z role.

    `value` is either a plain scalar/list/'auto'/False (applied uniformly to
    every role, passed through unchanged) or a per-role dict like
    ``{"y": False}`` (keys are exactly "x"/"y"/"z"; a role absent from the
    dict falls back to `default`, never to some other implicit value).
    """
    return value.get(role, default) if isinstance(value, dict) else value


def _z_name_entries(z):
    """`z` as a list if it is a string or a non-empty list/tuple/array/Index/Series of strings
    and paths (axis names and/or files), else None (data: arrays, tables, images)."""
    if isinstance(z, str):
        return [z]
    if isinstance(z, (list, tuple, np.ndarray, pd.Index, pd.Series)):
        entries = list(z)
        if entries and all(isinstance(s, (str, Path)) for s in entries):
            return entries
    return None


# ==================================================================================================
# DEFINE CLASS
# ==================================================================================================

class NiSpace:
    """
    Main analysis object for spatial colocalization / imaging-transcriptomics-style
    workflows between a set of X (predictor) maps and a set of Y (target) maps,
    with optional Z covariate maps. Import via ``from nispace import NiSpace``.

    Typical usage follows a fixed pipeline of method calls, each acting on and
    updating the same object:

    1. Construct with `x`/`y`/(optional `z`) and a `parcellation`, then call
       :meth:`fit` to parcellate/validate the data.
    2. Optionally reduce/clean/transform the data: :meth:`reduce_x`,
       :meth:`clean_y`, :meth:`transform_y`, :meth:`transform_z`.
    3. Compute colocalization statistics between X and Y with :meth:`colocalize`.
    4. Optionally decompose a colocalization result region-by-region with
       ``nispace.diagnostics.regional_influence`` / ``regional_contribution``.
    5. Assess significance via permutation testing with :meth:`permute`, then
       :meth:`correct_p` for multiple comparisons and/or
       :meth:`normalize_colocalizations` against the null distribution.
    6. Retrieve results with the `get_*` methods (`get_x`, `get_y`, `get_z`,
       `get_colocalizations`, `get_p_values`, ...), visualize with :meth:`plot` /
       :meth:`plot_brain`, and persist the object with :meth:`save` / :meth:`load`
       (aliases of :meth:`to_pickle` / :meth:`from_pickle`) / :meth:`copy`.

    Attributes
    ----------
    `NiSpace` has no public instance attributes. All state (data, colocalization
    results, null distributions, p-values, parcellation, and internal settings) is
    stored on private, underscore-prefixed attributes and is not meant to be
    accessed directly — use the `get_*` methods instead.
    """

    def __init__(self, 
                 x: Union[np.ndarray, pd.DataFrame, pd.Series, 
                          List[Union[str, Path, nib.Nifti1Image, nib.GiftiImage]],
                          Dict[str, Union[str, Path, nib.Nifti1Image, nib.GiftiImage]]], 
                 y: Union[np.ndarray, pd.DataFrame, pd.Series, 
                          List[Union[str, Path, nib.Nifti1Image, nib.GiftiImage]],
                          Dict[str, Union[str, Path, nib.Nifti1Image, nib.GiftiImage]]] = None, 
                 z: Union[str, List[str],
                          np.ndarray, pd.DataFrame, pd.Series,
                          List[Union[str, Path, nib.Nifti1Image, nib.GiftiImage]],
                          Dict[str, Union[str, Path, nib.Nifti1Image, nib.GiftiImage]]] = None,
                 x_labels: Sequence[str] = None, 
                 y_labels: Sequence[str] = None, 
                 z_labels: Sequence[str] = None, 
                 data_space: Optional[Literal["MNI152NLin6Asym", "MNI152NLin2009cAsym", "fsaverage", "fsLR"]] = None,
                 standardize: Union[Literal["x", "y", "z", "xy", "xz", "yz", "xyz"], bool] = "xz", 
                 drop_nan: bool = False,    
                 parcellation: Union[str, Path, nib.Nifti1Image, nib.GiftiImage] = None, 
                 parcellation_labels: Sequence[str] = None, 
                 parcellation_space: Optional[Literal["MNI152NLin6Asym", "MNI152NLin2009cAsym", "fsaverage", "fsLR"]] = None,
                 parcellation_hemi: Union[Literal["R", "L"], Sequence[Literal["L", "R"]]] = ["L", "R"], 
                 parcellation_symmetric: bool = False,
                 parcellation_idc_lh: Sequence[int] = None,
                 parcellation_idc_rh: Sequence[int] = None,
                 parcellation_idc_sc: Sequence[int] = None,
                 parcellation_dist_mat: Union[np.ndarray, pd.DataFrame] = None,
                 parcellation_spin_mat: np.ndarray = None,
                 load_dist_mat: bool = True,
                 # False by default: spin-rotation files are large (e.g. ~5GB per
                 # hemisphere, decompressed, for a 1000-parcel cortical atlas) and
                 # Parcellation.from_nispace_library() loads them EAGERLY (for every
                 # available space) when this is True -- unlike dist_mat, there's no
                 # cheap lazy-spec path here. Only spin-test null methods
                 # (cornblath/alexander_bloch/vasa/hungarian/baum) need this at all;
                 # permute() fetches it lazily on demand (Parcellation.get_spin_mat(),
                 # itself lazy per-space) when one of those is actually requested, so
                 # eager loading here is wasted for the common (non-spin) case. Set
                 # True explicitly if you want it pre-loaded at fit() time.
                 load_spin_mat: bool = False,
                 resampling_target: Literal["data", "parcellation"] = "data",
                 n_proc: int = 1,
                 seed: int = None,
                 verbose: bool = True,
                 dtype: Union[type, str] = np.float32,
                 binary_y: bool = False,
                 **kwargs):
        """
        Initialize the NiSpace object. 
        On initialization, the parameters are only stored. Processing is done with NiSpace.fit().
        
        Parameters
        ----------
        x : array-like of shape(n_reference, n_parcels) or shape(n_parcels) or len(n_reference) list-like of image data
            The reference maps (e.g., pet or mRNA data). Can be a numpy array, pandas DataFrame, 
            pandas Series, a list or a dictionary containing (paths to) image objects. If a 
            dictionary, the keys are the names of the maps, but will be overridden by x_labels.
        y : array-like of shape(n_target, n_parcels) or shape(n_parcels) or len(n_target) list-like of image data, optional
            The target data (i.e., usually your maps of interest). Data types can be the same as 
            for x. Default is None. If None, NiSpace will create a copy of the reference maps to 
            evaluate reference map-to-map intercorrelations.
        z : str, list of str, or array-like, optional
            Covariate maps to regress out of X and/or Y before colocalization. Can be one or
            several named axes (see :func:`~nispace.datasets.fetch_axes`): tissue probability
            (``"gm"``, ``"wm"``, ``"csf"``, ``"veins"``, ``"arteries"``), geometry
            (``"radial"``, ``"ap"``, ``"si"``, ``"lr"``, ``"medlat"``, ``"coords"``), parcel
            shape (``"size"``, ``"area"``, ``"dispersion"``, ``"elongation"``,
            ``"parcelgeom"``), compartment (``"cxsc"``), Moran eigenvectors (``"mem1"``, ...),
            or cortical hierarchy (``"saaxis"``, ``"fcgradient1"``, ``"fcgradient2"``,
            ``"t1t2"``, ``"thickness"``, ``"sulc"``, ``"curv"``). Axes must cover every parcel
            (e.g. cortical-hierarchy maps cannot be used with cortex+subcortex parcellations).
            Alternatively, accepts a numpy array, pandas DataFrame/Series, or a list of image
            paths/objects. Axis names and files cannot be mixed in one list: to combine them,
            concatenate the :func:`~nispace.datasets.fetch_axes` table with your parcellated
            maps and pass the result. Default is None.
            When Z is provided and :meth:`colocalize` is called with its default
            ``regress_z=True``, Z is regressed from X and Y before computing the colocalization
            (for ``"pearson"``/``"spearman"``: a partial correlation). Plots mark the Z
            regression. Pass ``regress_z=False`` to :meth:`colocalize` to suppress regression
            even when Z is set.
        x_labels : sequence of str, optional
            Labels for the x data. Default is None. If None and x is DataFrame or Series, the 
            labels are taken from x's index (DataFrame) or name (Series).
        y_labels : sequence of str, optional
            Labels for the y data. Default is None. If None and y is DataFrame or Series, the 
            labels are taken from y's index (DataFrame) or name (Series).
        z_labels : sequence of str, optional
            Labels for the z data. Default is None. If None and len(z) == len(y) any y is DataFrame 
            or Series, the labels are taken from y's (not z's) index (DataFrame) or name (Series).
        data_space : str or list of str, optional
            The space in which the (x,y,z) data is defined, e.g. "MNI152NLin6Asym",
            "MNI152NLin2009cAsym" (or any MNI space accepted by :func:`~nispace.transform.mni_to_mni`),
            "fsaverage" or "fsLR". Default None: MNI volume data with an unspecified template
            ("MNI152"). MNI-to-MNI transforms (EasyReg) between data and parcellation are only applied
            if both spaces are given as specific, different MNI spaces; an unspecified space never
            triggers one.
        standardize : str or bool, optional
            Whether to standardize the parcellated (x,y,z) data within each map across parcels. 
            Default is "xz". If True, will standardize all data. If (combination of) "x", "y", 
            or "z", will standardize only the respective data array.
        drop_nan : bool, optional
            Whether to drop NaN values. Default is False. NaN values should be handled case-by-case 
            in all following analyses, so False is a good choice. 
        parcellation : str, Path, Nifti1Image, or GiftiImage, optional
            The parcellation image to use. Default is None. Required in following cases: 
            1) if image (paths) are passed to x, y, or z; 2) if z is a TPM shortcut string; 3) if "map" permutation
            is used in NiSpace.permute(); 4) if distance-based cross-validation is used. Cases 3/4
            apply even if initial data is passed pre-parcellated in arrays.
        parcellation_labels : sequence of str, optional
            Labels of a custom parcellation's parcels, in the order of their image values (the
            i-th label belongs to the i-th smallest non-zero value). Default is None: integrated
            parcellations bring their own labels; parcels of a custom parcellation are named
            by their image values ("1", "2", ...), and parcellated (DataFrame/Series) input is
            then read in that order. Prefixes 'hemi-L_' / 'hemi-R_' assign parcels to a
            hemisphere (used by the null maps).
        parcellation_space : str, optional
            The space in which the parcellation is defined. See data_space for details. Default None:
            integrated parcellations use the image matching `data_space` (MNI152NLin6Asym preferred for
            unspecified MNI data); custom volumetric parcellations are assumed to be in the data space
            (MNI152NLin6Asym if that is unspecified), custom surface parcellations are inferred from the
            image.
        parcellation_hemi : sequence of str, optional
            The hemispheres in which the parcellation if defined if parcellation_space is 
            "fsaverage" or "fslr". Default is ["L", "R"].
        parcellation_dist_mat : array-like of shape(n_parcels, n_parcels), optional
            The distance matrix for the parcellation. Default is None. Required as described in
            cases 3) and 4) for parcellation.
        parcellation_symmetric : bool, optional
            Whether the left and right parcels of a custom parcellation are mirror images of each
            other, matched by label ('hemi-L_' / 'hemi-R_' prefixes). Required for
            ``Parcellation.make_bilateral()``. Default is False.
        parcellation_spin_mat : tuple of np.ndarray, optional
            Precomputed spin rotations (left, right) of a custom surface parcellation, for the
            spin-based null maps in :meth:`permute`. Default is None.
        parcellation_idc_lh, parcellation_idc_rh, parcellation_idc_sc : None
            No effect; giving them raises a TypeError. They will be removed in 0.2.0. The parcels'
            hemispheres come from `parcellation_labels` (see above).
        resampling_target : str, optional
            The target for resampling. Options: "data" (default) or "parcellation". If "data", the
            parcellation is resampled to the data space before application (nearest neighbor). 
            If "parcellation", the data is resampled to the parcellation space (linear). 
            Resampling only works in MNI -> MNI and MNI -> mni/fsaverage/fslr direction; if, e.g., 
            input data is in MNI space and parcellation is in fsaverage, resampling_target will be
            forced to "parcellation", as MNI -> fsaverage/fslr transformation is not supported.
        n_proc : int, optional
            The number of processes to use in joblib parallelization. Default is 1. -1 will use as
            many processes as cores are detected.
        seed : int, optional
            Default random seed, used by :meth:`reduce_x`, :meth:`colocalize`, and
            :meth:`permute` whenever their own ``seed`` argument is left at
            ``None``. Passing ``seed`` directly to one of those methods
            overrides this default for that call only.
        verbose : bool, optional
            Whether to print (a lot of) verbose output. Default is True.
        dtype : data-type, optional
            The data type to use for the arrays. Default is np.float32 to save memory.

        Returns
        -------
        None
        """
        
        self._x = x
        self._x_with_self = False
        self._y = y
        self._z = z
        self._x_lab = x_labels
        self._y_lab = y_labels
        self._z_lab = z_labels
        if data_space is None:
            data_space = "MNI152"  # MNI volume space, template unspecified: never triggers MNI-to-MNI warps
        if isinstance(data_space, str):
            data_space = [data_space] * 3
        elif isinstance(data_space, (list, tuple)) & len(data_space)==1:
            data_space = data_space * 3
        elif isinstance(data_space, (list, tuple)) & len(data_space)==3:
            pass
        else:
            lgr.critical_raise("'data_space' must be a string, a list with len==1 or a list with "
                               f"len==3! Is {type(data_space)}.",
                               ValueError)
        self._data_space = data_space
        if "parc" in kwargs and parcellation is None:
            parcellation = kwargs.pop("parc")
        _check_kwargs(lgr, kwargs, set(), "NiSpace()",
                      signature=_signature_names(NiSpace.__init__))
        # parcellation_idc_*: removed_in="0.2.0" (drop the parameters). Unused since the
        # Parcellation rewrite: hemispheres and subcortex come from the parcellation itself
        _idc_given = [n for n, v in [("parcellation_idc_lh", parcellation_idc_lh),
                                     ("parcellation_idc_rh", parcellation_idc_rh),
                                     ("parcellation_idc_sc", parcellation_idc_sc)] if v is not None]
        if _idc_given:
            lgr.critical_raise(
                f"{_idc_given} had no effect and will be removed in 0.2.0. The parcels' hemispheres "
                "are taken from the parcel labels (prefix 'hemi-L_' / 'hemi-R_') or, for "
                "unlabelled parcels of a volume, from the side holding most of their voxels; "
                "for a surface parcellation, from its (left, right) files. Name the parcels "
                "accordingly with 'parcellation_labels'.", TypeError)
        # Convert tuple/list combined parcellation to "+" string before type dispatch
        if isinstance(parcellation, (tuple, list)) and all(isinstance(p, str) for p in parcellation):
            parcellation = "+".join(parcellation)
        # custom image/path parcellations are built immediately; integrated strings
        # and already-constructed Parcellation objects are handled in fit()
        if parcellation is None:
            self._parc = None
        elif not isinstance(parcellation, (str, Parcellation)):
            # image or path → build Parcellation immediately
            self._parc = Parcellation.from_path(
                source=parcellation,
                space=parcellation_space or _unspecified_parc_space(parcellation, self._data_space[1]),
                labels=parcellation_labels,
                dist_mat=parcellation_dist_mat,
                spin_mat=parcellation_spin_mat,
                symmetric=parcellation_symmetric,
                hemi=parcellation_hemi,
                verbose=verbose,
            )
        else:
            # string name or existing Parcellation object → resolved in fit()
            self._parc = {
                "parc": parcellation,
                "labels": parcellation_labels,
                "space": parcellation_space,
                "hemi": parcellation_hemi,
                "symmetric": parcellation_symmetric,
                "idc_lh": parcellation_idc_lh,
                "idc_rh": parcellation_idc_rh,
                "idc_sc": parcellation_idc_sc,
            }
        self._parc_dist_mat = {
            "null_maps": parcellation_dist_mat
        }
        if not isinstance(parcellation_dist_mat, tuple):
            self._parc_dist_mat["cv"] = parcellation_dist_mat
        # options of the distance matrices computed by _get_dist_mat (absent: precomputed)
        self._parc_dist_mat_options = {}
        self._parc_spin_mat = parcellation_spin_mat
        self._load_dist_mat = load_dist_mat
        self._load_spin_mat = load_spin_mat
        self._resampl_target = resampling_target
        self._n_proc = n_proc
        self._seed = seed
        self._drop_nan = drop_nan
        self._dtype = dtype
        self._verbose = verbose
        if standardize == True:
            self._zscore = "xyz"
        elif standardize in [None, False]:
            self._zscore = ""
        else:
            self._zscore = standardize
        self._transform_count = 0
        
        # empty data storage dicts
        self._X_dimred = {}
        self._dimred = {}
        self._Y_trans = {}
        self._Y_trans_design = {}
        self._colocs = {}
        self._colocs_fun = {}
        self._coloc_kwargs_by_method = {}
        self._coloc_seed_by_method = {}
        self._nulls = {
            "_colocs": {}
        }
        self._p_colocs = {}
        self._z_colocs = {}
        self._corr_within = {}
        self._p_corr_within = {}
        self._cmp_within = {}
        self._p_cmp_within = {}
        # between-subject regressions done by clean_y(), replayed by Freedman-Lane group nulls
        self._clean_y_between_steps = []
        self._clean_y_fl_valid = True

        # defaults for get functions (IMPORTANT: this determines what coloc and get function will do!)
        self._last_settings = {
            "method": None,
            "X_reduction": False,
            "Y_transform": False,
            "xsea": False,
            "rank": False,
            "zy_matched": False,
            "regress_z": None,
            "perm": None,
            "mc_method": None,
            "z_method": "robust",
            "pooled_p": False,
            "maps_method": None,
            "cwr_method": None,
            "cwc_transform": None,
        }
        

        # binary Y mode
        self._binary_y = binary_y
        if binary_y:
            lgr.info("binary_y=True: Expecting Y input derived from binary maps "
                     "(e.g., cluster or network maps); background_value=False "
                     "for Y parcellation (unless explicitly overridden via "
                     "background_value={'y': ...} in .fit()).")
        if binary_y and "y" in self._zscore:
            self._zscore = self._zscore.replace("y", "")
            lgr.warning(
                "binary_y=True: Y data will not be z-standardized regardless of the "
                "'standardize' setting. Z-scoring would destroy the [0,1] range of "
                "parcellated binary maps."
            )

    # FIT ==========================================================================================
    
    def fit(self, **kwargs):
        """
        "Fit" the NiSpace class instance, i.e., check input and apply parcellation if necessary.
        Input and parameters are set on initialization.

        Parameters
        ----------
        **kwargs
            Any keyword argument accepted by :func:`parcellate_data` can be
            passed here and will override that function's defaults. The most
            commonly needed ones are:

            background_value : float, list, set, array, 'auto', False, or dict
                Value(s) treated as background, or ``False`` to disable
                background exclusion entirely (background/zero is then real
                data, e.g. for binary/coverage-style maps -- NaN is still
                always excluded regardless). ``'auto'`` (default) auto-detects
                a border-voxel/medial-wall value and combines it with exact
                ``0.0``. Also accepts a **per-role dict**,
                ``{"x": ..., "y": ..., "z": ...}``, to set X/Y/Z
                independently -- any of the above per key; roles absent from
                the dict fall back to ``'auto'``. Default: ``'auto'``

                ``NiSpace(binary_y=True)`` automatically applies
                ``background_value=False`` to Y only (an all-zero parcel in a
                binary/fractional cluster-coverage map is a genuine 0%-overlap
                result, not missing background); this default backs off only
                if the dict passed here explicitly contains a ``"y"`` key --
                a plain top-level scalar/list meant for X/Z does not affect it.
            report_background_parcels : bool
                Whether to explicitly flag (and log) all-background parcels.
                Such parcels are already NaN via empty-mean aggregation
                regardless of this flag, so it only affects whether they're
                recorded/logged, not the returned values. Always a no-op for
                a role resolved to ``background_value=False`` (e.g. Y under
                ``binary_y=True``). Default: False
            min_num_valid_datapoints : int, optional
                Minimum number of valid (non-background, non-NaN) datapoints
                required per parcel; parcels below this are set to NaN.
                Default: None
            min_fraction_valid_datapoints : float, optional
                Minimum fraction of valid (non-background, non-NaN)
                datapoints, relative to the parcel's total size in the
                resampled parcellation, required per parcel. Default: None

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        verbose = set_log(lgr, self._verbose)
        lgr.info("*** NiSpace.fit() - Data extraction and preparation. ***")
        
    
        ## handle parcellation
        if self._parc is not None:
            parc_obj = None
            # integrated parcellation
            if isinstance(self._parc, dict) and isinstance(self._parc["parc"], str):
                # check if parcellation is an integrated parcellation
                parc_integrated = _check_parcellation(self._parc["parc"], force_str=True, raise_not_found=False)
                if parc_integrated is not None:
                    # fetch full multi-space Parcellation (space=None → Parcellation object)
                    parc_obj = fetch_parcellation(
                        parcellation=parc_integrated,
                        hemi=self._parc["hemi"],
                        load_dist_mat=self._load_dist_mat,
                        load_spin_mat=self._load_spin_mat,
                        verbose=verbose,
                    )
            # already-constructed Parcellation object (e.g. after make_bilateral()): work on a
            # shallow copy, so space activation here or in permute() never changes the caller's
            # object
            elif isinstance(self._parc, dict) and isinstance(self._parc["parc"], Parcellation):
                parc_obj = copy.copy(self._parc["parc"])
            if parc_obj is not None:
                # activate space only when raw image data needs parcellating;
                # DataFrames/Series/ndarrays are already parcellated — everything
                # else (lists, paths, image objects, "gm" string, …) is raw
                needs_parcellating = any(
                    not isinstance(d, (pd.DataFrame, pd.Series, np.ndarray))
                    for d in [self._x, self._y, self._z] if d is not None
                )
                if needs_parcellating:
                    # unspecified parcellation space: use the image matching the (y) data space
                    active_space = parc_obj.get_image_for_dataspace(self._parc["space"] or self._data_space[1])
                    parc_obj.set_active_space(active_space)
                self._parc = parc_obj
                # populate dist_mat dict from Parcellation — use null space explicitly
                # (parc._space may be None when data is already parcellated)
                _ns_result = parc_obj.get_null_space()
                _null_dm_space = _ns_result[1][0] if isinstance(_ns_result[0], tuple) else _ns_result[0]
                dm = parc_obj.get_dist_mat(space=_null_dm_space, compute_if_missing=False)
                self._parc_dist_mat["null_maps"] = dm
                if not isinstance(dm, tuple):
                    self._parc_dist_mat["cv"] = dm
                # NOTE: spin_mat is intentionally NOT eagerly resolved here (unlike
                # dist_mat above). Spin-rotation files are large (e.g. ~5GB per
                # hemisphere, decompressed, for a 1000-parcel cortical atlas) and only
                # matter for spin-test null methods (cornblath/alexander_bloch/vasa/
                # hungarian/baum) -- the vast majority of calls (moran/burt/random/
                # variogram null methods, or no permute() call at all) never touch it.
                # `permute()` already fetches it lazily, on demand, only when a spin
                # method is actually requested (see the `_cx_m in _SPIN_METHODS` gate
                # further down) -- `self._parc_spin_mat` falls back to
                # `self._parc.get_spin_mat(...)` there, which itself only resolves the
                # underlying file on first access (Parcellation._ensure_spin_mat_loaded).
                # Eagerly calling `parc_obj.get_spin_mat(...)` here used to force that
                # resolution unconditionally at fit() time, even for calls that never
                # use it -- found via a real ~25GB memory report for a moran/random-only
                # workflow that just happened to use an integrated parcellation.

            # custom parcellation (string file path not matched as integrated)
            if not isinstance(self._parc, Parcellation):
                self._parc = Parcellation.from_path(
                    source=self._parc["parc"],
                    space=self._parc["space"] or _unspecified_parc_space(self._parc["parc"], self._data_space[1]),
                    labels=self._parc["labels"],
                    dist_mat=self._parc_dist_mat["null_maps"],
                    spin_mat=self._parc_spin_mat,
                    symmetric=self._parc["symmetric"],
                    hemi=self._parc["hemi"],
                    verbose=verbose,
                )

        ## extract input data
        # background_value resolution: a plain scalar/list/'auto'/False applies
        # uniformly to X/Y/Z (as merged into _input_kwargs below); a per-role
        # dict ({"x": ..., "y": ..., "z": ...}) is resolved independently per
        # role via _resolve_per_role, with roles absent from the dict falling
        # back to 'auto'.
        _bg_spec = kwargs.get("background_value", "auto")

        _input_kwargs = dict(
            parcellation=self._parc,
            resampling_target=self._resampl_target,
            n_proc=self._n_proc,
            verbose=verbose,
            dtype=self._dtype,
        ) | kwargs
        _input_kwargs["background_value"] = _resolve_per_role(_bg_spec, "x")

        # reference data -> usually e.g. PET atlases
        lgr.info("Checking input data for 'x' (should be, e.g., PET data):")
        self._X = parcellate_data(
            self._x,
            data_labels=self._x_lab,
            data_space=self._data_space[0],
            **_input_kwargs
        )
        lgr.info(f"Got 'x' data for {self._X.shape[0]} x {self._X.shape[1]} parcels.")

        # target data -> usually e.g. subject data or group-level outcome data
        if self._y is None:
            lgr.warning("No 'y' data detected. Will use 'X' as both reference and target data!")
            self._Y = self._X.copy()
            self._x_with_self = True
            if isinstance(self._zscore, str):
                if "x" in self._zscore and not "y" in self._zscore:
                    self._zscore += "y"
        else:
            lgr.info("Checking input data for 'y' (should be, e.g., subject data):")
            _input_kwargs_y = _input_kwargs.copy()
            _y_val = _resolve_per_role(_bg_spec, "y")
            _explicit_y = isinstance(_bg_spec, dict) and "y" in _bg_spec
            if self._binary_y and not _explicit_y:
                _y_val = False
            _input_kwargs_y["background_value"] = _y_val
            self._Y = parcellate_data(
                self._y,
                data_labels=self._y_lab,
                data_space=self._data_space[1],
                **_input_kwargs_y
            )
        lgr.info(f"Got 'y' data for {self._Y.shape[0]} x {self._Y.shape[1]} parcels.")
        
        # data to control correlations for
        if self._z is not None:
            lgr.info("Checking input data for z (should be, e.g., grey matter probability):")
            _z_list = _z_name_entries(self._z)
            _z_data_space = self._data_space[2]
            _input_kwargs_z = _input_kwargs.copy()
            _input_kwargs_z["background_value"] = _resolve_per_role(_bg_spec, "z")
            _is_axis = [is_axis_name(s) for s in _z_list] if _z_list is not None else [False]
            if _z_list is not None:
                # a string in z is either an axis name or a file path: anything else is a typo
                # (or an axis this nispace version doesn't know), never valid input
                _unknown = [s for s, a in zip(_z_list, _is_axis)
                            if not a and not os.path.exists(str(s))]
                if _unknown:
                    lgr.critical_raise(
                        " ".join(f"'z': '{s}' is neither a named axis nor an existing file."
                                 f"{_did_you_mean(s)}" for s in _unknown) +
                        f" {_valid_names_msg(with_default=False)} "
                        "See nispace.datasets.fetch_axes().", ValueError)
                if any(_is_axis) and not all(_is_axis):
                    _ax_in = [s for s, a in zip(_z_list, _is_axis) if a]
                    _files_in = [str(s) for s, a in zip(_z_list, _is_axis) if not a]
                    lgr.critical_raise(
                        f"'z' mixes named axes ({_ax_in}) with files ({_files_in}). "
                        "Pass either axis names only or files only. To combine both, build the "
                        "axes with nispace.datasets.fetch_axes(), parcellate your maps, "
                        "concatenate the two tables (pandas.concat) and pass the result as z.",
                        ValueError)

            # named axes (see nispace.datasets.fetch_axes): one code path for z= and fetch_axes.
            # TPMs on an integrated parcellation come from the precomputed per-parcellation table
            # (already background-treated); on a custom parcellation the raw TPM images are
            # parcellated with this object's z settings (resampling target, z background value).
            if all(_is_axis):
                _z_names, _ = resolve_axis_names(_z_list, self._parc)
                if not isinstance(self._parc, Parcellation):
                    lgr.critical_raise(f"z={_z_names} requires a parcellation.", ValueError)
                lgr.info(f"Building axis map(s) for z: {_z_names}.")
                _ax = build_axes(
                    self._parc, _z_names, require_complete=True, verbose=verbose,
                    parcellate_kwargs={k: v for k, v in _input_kwargs_z.items()
                                       if k not in ("parcellation", "verbose")})
                if _ax.shape[1] != self._X.shape[1]:
                    lgr.critical_raise(
                        f"Axis maps have {_ax.shape[1]} parcels, 'x' has {self._X.shape[1]}.",
                        ValueError)
                _z_lab = self._z_lab if self._z_lab is not None else _z_names
                if len(_z_lab) != len(_z_names):
                    lgr.critical_raise(f"Got {len(_z_lab)} z_labels for {len(_z_names)} z axes "
                                       f"({_z_names}).", ValueError)
                self._Z = pd.DataFrame(_ax.loc[_z_names].to_numpy(),
                                       index=list(_z_lab), columns=self._X.columns,
                                       dtype=self._dtype)
            else:
                self._Z = parcellate_data(
                    self._z,
                    data_labels=self._z_lab,
                    data_space=_z_data_space,
                    **_input_kwargs_z
                )
            lgr.info(f"Got 'z' data for {self._Z.shape[0]} x {self._Z.shape[1]} parcels.")
            
        else:
            self._Z = None
        
        ## check parcel number
        if self._X.shape[1] != self._Y.shape[1]:
            lgr.critical_raise("Got differing numbers of parcels in 'x' & 'y' data!", 
                               ValueError)
        if self._Z is not None:
            if self._X.shape[1] != self._Z.shape[1]:
                lgr.critical_raise("Got differing numbers of parcels in 'x'/'y' & 'z' data!", 
                                   ValueError)          
        
        # ## check distance matrix
        # if self._parc_dist_mat["null_maps"] is not None:
        #     dist_mat = load_distmat(self._parc_dist_mat["null_maps"])
        #     if not isinstance(dist_mat, tuple):
        #         dist_mat = dist_mat, 
        #     for d in dist_mat:
        #         if d.shape[0] != d.shape[1] != (self._X.shape[1] if len(dist_mat) == 1 
        #                                         else self._X.shape[1] / 2):
        #             lgr.warning(f"Provided distance matrix shape {d.shape} is not symmetric or "
        #                         f"does not fit with number of parcels in data ({self._X.shape[1]})!"
        #                         " Ignoring provided matrix.")
        #             dist_mat = None
        #             break
        #     self._parc_dist_mat["null_maps"] = dist_mat[0] if len(dist_mat) == 1 else dist_mat
            
        ## match parcels between x, y and z by label (never by column position): the labels of
        ## the first labelled table are the reference (with a parcellation, all tables already
        ## carry its labels); tables with default integer columns are read in that order
        _tabs = {"x": self._X, "y": self._Y, "z": self._Z}
        _ref = next((k for k, t in _tabs.items()
                     if t is not None and not _has_positional_columns(t)), None)
        if _ref is not None:
            for k, t in _tabs.items():
                if t is not None and k != _ref:
                    _tabs[k] = _align_parcel_columns(lgr, t, _tabs[_ref].columns,
                                                     f"'{k}' data", ref=f"'{_ref}' data")
            self._X, self._Y, self._Z = _tabs["x"], _tabs["y"], _tabs["z"]
        
        ## deal with nan's
        self._nan_bool = pd.concat([self._X, self._Y, self._Z], axis=0).isnull().any(axis=0)
        self._no_nan = np.array(~self._nan_bool)
        # case remove nan parcels completely
        if self._drop_nan==True:
            lgr.warning(f"Dropping {np.sum(self._nan_bool)} parcels with nan's. "
                        "This might lead to problems with null map generation!")
            self._X = self._X.loc[:, self._no_nan]
            self._Y = self._Y.loc[:, self._no_nan]
            if self._Z is not None:
                self._Z = self._Z.loc[:, self._no_nan]
            self._nan_bool = pd.concat([self._X, self._Y, self._Z], axis=0).isnull().any(axis=0)
            self._no_nan = np.array(~self._nan_bool)
            
        # get column (parcel) indices and labels with nan's
        self._nan_cols = list(np.where(self._nan_bool==True)[0])
        self._nan_labs = list(self._nan_bool[self._nan_bool].index)
            
        ## parcel number
        self._n_parcels = self._X.shape[1]
        
        ## update data labels
        self._x_lab = self._X.index
        self._y_lab = self._Y.index
        
        ## z-standardization
        if self._zscore:
            self._zscore = self._zscore.lower()
            if "x" in self._zscore:
                lgr.info("Z-standardizing 'X' data.")
                self._X = zscore_df(self._X, along="rows")
            if "y" in self._zscore:
                lgr.info("Z-standardizing 'Y' data.")
                self._Y = zscore_df(self._Y, along="rows")
            if ("z" in self._zscore) & (self._Z is not None):
                lgr.info("Z-standardizing 'Z' data.")
                self._Z = zscore_df(self._Z, along="rows")

        ## warn on accidental duplicate rows (e.g. the same reference/subject map included
        # twice) -- cheap diagnostic, not a dedup path; NaN-safe via pandas .duplicated()
        for _name, _data in (("X", self._X), ("Y", self._Y), ("Z", self._Z)):
            if _data is not None:
                if (_name == "X") and ("set" in _data.index.names):
                    # set-indexed X: label-based check (within-set duplicates dropped,
                    # maps in several sets reported)
                    self._X = _check_x_set_duplicates(self._X)
                    continue
                _n_dup = int(_data.duplicated().sum())
                if _n_dup:
                    lgr.warning(f"{_n_dup} duplicate row(s) found in '{_name}' data -- if "
                                "unintended, check your input for accidentally repeated maps.")

        ## fresh Y: no covariate regressions recorded yet
        self._clean_y_between_steps = []
        self._clean_y_fl_valid = True

        ## return complete object
        return self


    # REDUCE DIMENSIONS ============================================================================
    
    def reduce_x(self, reduction, 
                 mean_by_set=False, weighted_mean=False,
                 n_components=None, min_ev=None, fa_method="minres", fa_rotation="promax",
                 seed=None, store=True, verbose=None):
        """
        Reduce the X data to a smaller number of maps/components before
        colocalization -- either by aggregating (mean/median, optionally per
        ``"set"``) or by a proper dimensionality reduction (PCA/ICA/FA). The
        result is stored under ``reduction`` and picked up by
        :meth:`get_x`/:meth:`colocalize`/etc. via their ``X_reduction`` argument.

        Parameters
        ----------
        reduction : str
            One of:

            * ``"mean"`` / ``"median"`` -- parcel-wise mean/median across X maps
              (optionally per ``"set"``, see ``mean_by_set``).
            * ``"pca"`` -- principal component analysis (``sklearn.PCA``).
            * ``"ica"`` -- independent component analysis (``sklearn.FastICA``);
              has no explained-variance concept, so ``min_ev`` has no effect.
            * ``"fa"`` -- factor analysis on the correlation matrix of the X maps
              (extraction via ``statsmodels.multivariate.factor.Factor``); component
              scores are regression (Thurstone) factor scores.

            Any other value raises ``ValueError``.
        mean_by_set : bool, default False
            For ``"mean"``/``"median"``, group X maps by their ``"set"``
            MultiIndex level before aggregating. Raises ``ValueError`` if X has
            no ``"set"`` level.
        weighted_mean : bool, default False
            For ``"mean"``/``"median"``, weight maps by a ``"weight"``
            MultiIndex level on X. Raises ``ValueError`` if X has no
            ``"weight"`` level.
        n_components : int, optional
            Number of components to keep for ``"pca"``/``"ica"``/``"fa"``
            (``TypeError`` for ``"mean"``/``"median"``). Defaults to the maximum
            possible (one component per parcel) if neither this nor ``min_ev``
            is given.
        min_ev : float, optional
            Minimum cumulative explained-variance (EV) fraction; if given, overrides
            ``n_components`` for ``"pca"``/``"fa"`` by picking the smallest
            sufficient number of components/factors, which's cumulative EV exceeds 
            ``min_ev``. Ignored if not applicable.
        fa_method : {"minres", "ml"}, default "minres"
            Factor-extraction method: ``"minres"`` (minimum residual, via iterated
            principal-axis factoring) or ``"ml"`` (maximum likelihood). Only used for
            ``"fa"``.
        fa_rotation : {"promax", "varimax", None}, default "promax"
            Rotation: ``"promax"`` (oblique; factors may correlate), ``"varimax"``
            (orthogonal) or ``None``; both with Kaiser normalization, as in R's
            ``psych``. Factor signs are set so that each factor's loadings sum to
            >= 0, and factors are sorted by explained variance. Only used for ``"fa"``.

            .. versionchanged:: 0.1.0
               Factor analysis no longer uses the ``factor_analyzer`` package; only
               the extraction methods and rotations listed here are available.
               Results agree with ``factor_analyzer`` 0.5.1 to about 1e-3.
        seed : int, optional
            Random seed. Only used by ``"ica"``. Defaults to the seed set at
            init (``NiSpace(seed=...)``) if not given here.
        store : bool, default True
            Store the reduced X (accessible via ``get_x(X_reduction=reduction)``)
            and, for ``"pca"``/``"ica"``/``"fa"``, its per-component metadata
            (explained variance, loadings), and remember ``reduction`` as the
            "last used" X reduction for subsequent calls.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        NiSpace, pandas.DataFrame, or tuple
            ``self`` if ``store=True`` (default). Otherwise, for
            ``"mean"``/``"median"``: the reduced X DataFrame. For
            ``"pca"``/``"ica"``/``"fa"``: a tuple ``(X_reduced, ev, loadings)``,
            where ``ev`` is the per-component explained variance (``None`` for
            ``"ica"``) and ``loadings`` is a DataFrame of each original
            parcel/map's association with each retained component.
        """
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)
        lgr.info("*** NiSpace.reduce_x() - X dimensionality reduction. ***")
        seed = seed if seed is not None else self._seed

        ## check if fit was run
        self._check_fit()
        if self._X.shape[0] <= 1:
            lgr.critical_raise(f"For X dimensionality reduction, X data has to be more than "
                               f"one map ({self._X.shape[0]})!",
                               ValueError)
        # options of the other reduction kind would be ignored
        _red = str(reduction).lower()
        if _red in ("mean", "median"):
            _given = [k for k, v in (("n_components", n_components), ("min_ev", min_ev))
                      if v is not None]
            _only = "'pca', 'ica' or 'fa'"
        elif _red in ("pca", "ica", "fa"):
            _given = [k for k, v in (("mean_by_set", mean_by_set),
                                     ("weighted_mean", weighted_mean)) if v]
            _only = "'mean' or 'median'"
        else:
            _given = []
        if _given:
            lgr.critical_raise(f"reduce_x('{reduction}'): {', '.join(_given)} only apply to "
                               f"reduction {_only}.", TypeError)

        ## get X data (so this function can be run on direct X input data)
        _X = self._X
        # maps in several sets would enter the reduction once per membership (double weight);
        # only a set-wise mean/median handles sets as intended
        if not (reduction.lower() in ["mean", "median"] and mean_by_set):
            _warn_maps_in_several_sets(_X, f"reduce_x('{reduction}')")

        ## case mean or median
        if reduction.lower() in ["mean", "median"]:
            lgr.info(f"Calculating parcelwise{' weighted' if weighted_mean else ''} "
                     f"{reduction}{' by set' if mean_by_set else ''} of X data.")
            
            if weighted_mean and "weight" not in _X.index.names:
                lgr.critical_raise("weighted_mean=True needs a 'weight' level in the X index "
                                   "(X from a collection with weights).", ValueError)
            if mean_by_set and "set" not in _X.index.names:
                lgr.critical_raise("mean_by_set=True needs a 'set' level in the X index "
                                   "(X from a collection with sets).", ValueError)

            _X_reduced = mean_by_set_df(_X, mean_by_set, weighted_mean, reduction)
            
        ## case PCA / case ICA / case FA
        elif reduction.lower() in ["pca", "ica", "fa"]:
            lgr.info(f"Calculating {reduction.upper()} on X data.")
            _X_reduced, ev, loadings = _reduce_dimensions(
                data=_X.values[:, self._no_nan].T, 
                method=reduction, 
                n_components=n_components, 
                min_ev=min_ev,
                fa_method=fa_method, 
                fa_rotation=fa_rotation,
                seed=seed
            )
            # save
            _X_reduced = fill_nan(
                data=pd.DataFrame(
                    data=_X_reduced.T, 
                    index=[f"c{i}" for i in range(_X_reduced.shape[1])], 
                    columns=_X.iloc[:, self._no_nan].columns, 
                    dtype=self._dtype
                ),
                idx=self._nan_cols, 
                idx_label=self._nan_labs, 
                which="col"
            )
            loadings = pd.DataFrame(
                data=loadings, 
                columns=_X_reduced.index, 
                index=_X.index, 
                dtype=self._dtype
            )
            ev = pd.Series(
                data=ev,
                name="ev",
                index=[f"c{i}" for i in range(_X_reduced.shape[0])],
                dtype=self._dtype
            )         
        
        ## case not defined
        else:
            lgr.critical_raise(f"Dimensionality reduction '{reduction}' not defined! "
                               "Choose 'mean', 'median', 'pca', 'ica' or 'fa'.", ValueError)
                        
        ## save and return     
        if store:
            self._X_dimred[_get_df_string(kind="xdimred", xdimred=reduction)] = _X_reduced
            if reduction in ["pca", "ica", "fa"]:
                self._dimred[reduction] = dict(
                    method=reduction,
                    n_components=_X_reduced.shape[0],
                    min_ev=min_ev,
                    loadings=loadings
                )
                if reduction in ["pca", "fa"]:
                    self._dimred[reduction]["ev"] = ev
                if reduction=="fa":
                    self._dimred[reduction]["fa_method"] = fa_method
                    self._dimred[reduction]["fa_rotation"] = fa_rotation
            self._set_last(X_reduction=reduction)

            ## return
            return self

        if reduction in ["pca", "ica", "fa"]:
            return _X_reduced, ev, loadings
        else:
            return _X_reduced
        
    
    # CLEAN ========================================================================================
    
    def clean_y(self, how,
                covariates_within=None,
                covariates_between=None,
                protect=None,
                within_y_specific=False,
                plot_design_between=False,
                n_proc=None, replace=True, verbose=None):
        """
        Regress covariates out of Y, "within" (across parcels, per map) and/or
        "between" (across maps/subjects, per parcel).

        "Within" regression removes a per-parcel confound from each Y map
        individually -- e.g. regressing a grey-matter probability map out of an
        MRI map so that the result reflects tissue-corrected signal rather than 
        partial-volume effects. "Between" regression removes subject/map-level 
        confounds shared across parcels -- e.g. age, sex, or scan site -- fit 
        and applied jointly across all parcels via one design matrix. 
        The two are independent and can be combined in one call.

        Parameters
        ----------
        how : str or list of str
            Which regression(s) to perform: ``"within"``, ``"between"``, or both.
        covariates_within : array-like or "z", optional
            Per-parcel covariate map(s) to regress out of each Y map. Required if
            ``"within" in how``, ``TypeError`` otherwise. The literal string ``"z"``/``"Z"`` regresses the Z data
            provided at :meth:`fit` instead of an explicit array (raises if no Z
            was provided). A single covariate map is broadcast to every Y map
            unless ``within_y_specific=True``, in which case one covariate map per
            Y row is expected.
        covariates_between : array-like, Series, or DataFrame, optional
            Subject/map-level covariate(s) to regress out across parcels. Required
            if ``"between" in how``, ``TypeError`` otherwise. Categorical columns
            (object/string/categorical dtype, or a column named ``"site"``,
            ``"groups"``, ``"subjects"`` or a common variant of these, whatever
            its dtype; case, ``_``, ``-`` and spaces in names are ignored) are
            one-hot encoded; continuous columns are used as-is. A categorical
            column with a different value in every row (e.g. subject IDs) raises
            a ``ValueError``. Rows with a missing value in any column are excluded
            from the fit and are NaN in the cleaned data.

            .. versionchanged:: 0.1.0
               ComBat harmonization (``combat`` and the other ``combat_*``
               parameters) was removed. Harmonize the data before NiSpace, or pass
               the site as a categorical column here: site regression is accounted
               for exactly in group permutation (Freedman-Lane).
        protect : array-like, Series, or DataFrame, optional
            Covariates to hold constant (partial out) while regressing
            ``covariates_between``, without themselves being removed from Y --
            typically group/subject design columns that should not be regressed
            away. Only with ``"between"`` (``TypeError`` otherwise). Encoded as
            ``covariates_between``: name the columns ``"groups"`` and, for
            dependent designs (repeated measures), ``"subjects"`` so that numeric codes are one-hot
            encoded (one column per subject models within-subject effects).
        within_y_specific : bool, default False
            If True, ``covariates_within`` supplies one covariate map per Y row
            instead of a single map broadcast to all rows. Only with ``"within"``.
        plot_design_between : bool, default False
            Plot the between-subject design matrix (diagnostic only, no effect on
            the result). Only with ``"between"``.
        n_proc : int, optional
            Number of parallel processes for the per-parcel/per-subject
            regression loops. Defaults to the value set at init.
        replace : bool, default True
            Overwrite ``self`` 's stored Y with the cleaned result. If False, the
            cleaned data is computed and returned but the object's Y is left
            untouched.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        NiSpace or pandas.DataFrame
            ``self`` if ``replace=True`` (default), else the cleaned Y data (same shape,
            columns, and index as the input Y).
        """
        from .core.clean_y import _clean_y_within, _clean_y_between
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)
        lgr.info("*** NiSpace.clean_y() - Y covariate regression. ***")
        self._check_fit()
        n_proc = self._n_proc if n_proc is None else n_proc

        if isinstance(how, str):
            how = [how]
        if not isinstance(how, (list, tuple, set)) or \
                not all(h in ["within", "between"] for h in how):
            lgr.critical_raise(
                f"'how' must be (list of) 'within' and/or 'between', got {how!r}.", ValueError)
        # each regression needs its covariates; options of a regression not run would be ignored
        for kind, cov in (("within", covariates_within), ("between", covariates_between)):
            if kind in how and cov is None:
                lgr.critical_raise(f"how includes '{kind}' but covariates_{kind} is None.",
                                   ValueError)
        _unused = [name for name, value, kind in (
            ("covariates_within", covariates_within is not None, "within"),
            ("within_y_specific", within_y_specific, "within"),
            ("covariates_between", covariates_between is not None, "between"),
            ("protect", protect is not None, "between"),
            ("plot_design_between", plot_design_between, "between"),
        ) if value and kind not in how]
        if _unused:
            lgr.critical_raise(f"{', '.join(_unused)} only apply if 'how' includes the "
                               f"matching regression; how={list(how)}.", TypeError)

        Y = self._Y
        Y_arr = np.array(Y)

        # within: regression across parcels per map
        if "within" in how:
            if replace and getattr(self, "_clean_y_between_steps", None):
                # group nulls replay only the between steps (Freedman-Lane, see permute()); a
                # within step applied after them can't be replayed
                self._clean_y_fl_valid = False
                lgr.warning("Within-map regression after a between-subject regression: group "
                            "permutation nulls can't account for the between-subject covariates "
                            "(Freedman-Lane) anymore. Regress 'within' before 'between' (one "
                            "clean_y(how=['within', 'between']) call does this).")
            lgr.info("Performing covariate regression within map/subjects (e.g., grey matter maps).")
            Y_arr, used_z, _ = _clean_y_within(
                Y_arr=Y_arr,
                covariates_within=covariates_within,
                Z=self._Z,
                n_maps=Y.shape[0],
                n_parcels=Y.shape[1],
                within_y_specific=within_y_specific,
                n_proc=n_proc,
                dtype=self._dtype,
                verbose=verbose,
            )
            if used_z and replace:  # the stored Y no longer contains Z (colocalize() skips Y)
                self._clean_y_z = True

        # between: regression across subjects
        if "between" in how:
            lgr.info("Performing covariate regression between maps/subjects (e.g., age, sex, site).")
            Y_arr, between_design = _clean_y_between(
                Y_arr=Y_arr,
                covariates_between=covariates_between,
                n_subjects=Y.shape[0],
                protect=protect,
                plot_design_between=plot_design_between,
                n_proc=n_proc,
                dtype=self._dtype,
                verbose=verbose,
                return_design=True,
            )
            # record the regression for Freedman-Lane group nulls (see permute())
            if replace:
                steps = getattr(self, "_clean_y_between_steps", None) or []
                if steps:
                    # the data before the first between step is what the nulls start from
                    between_design.pop("Y_pre")
                steps.append(between_design)
                self._clean_y_between_steps = steps


        Y = pd.DataFrame(Y_arr, columns=Y.columns, index=Y.index, dtype=self._dtype)
        if replace:
            self._Y = Y
            return self
        return Y
    
    
    # TRANSFORM Y ==================================================================================    
        
    def transform_y(self, transform, groups=None, subjects=None, Y=None,
                    Y_name="Y", store=True, verbose=None):
        """
        Apply a group-comparison or aggregation formula to Y, turning per-subject
        or per-group raw maps into a single comparison/summary map (e.g. an effect
        size, a z-score, or a group mean) that colocalize() can then use in place
        of the raw Y data.

        Parameters
        ----------
        transform : str
            Formula string, e.g. ``"hedges(a,b)"``, ``"zscore(a,b)"``,
            ``"mean(y)"``. ``y`` is the whole input; ``a`` and ``b`` are the two
            groups defined by ``groups``. In every two-group formula, ``a`` is the
            group of interest and ``b`` the reference (e.g. ``hedges(a,b)`` is
            positive where ``a > b``; ``zscore(a,b)`` maps ``a`` relative to ``b``).

            **Direction.** ``a`` is the smaller or alphabetically first group label:
            with labels 0/1, ``a`` = 0; with ``"control"``/``"patient"``, ``a`` =
            ``"control"``, so ``"hedges(a,b)"`` is control minus patient. To set
            the direction explicitly, write the group labels in place of ``a``
            and ``b`` (case-insensitive), e.g. ``"hedges(patient,control)"``,
            ``"zscore(AN,HC)"``, ``"elemdiff(ses-2,ses-1)"``, ``"hedges(1,0)"``.
            The two arguments can also be separated by a minus sign:
            ``"hedges(patient-control)"`` is ``"hedges(patient,control)"`` (en
            dashes and minus signs are read as ``-``). The formula is stored and
            retrieved under the name as written (e.g.
            ``get_y(Y_transform="hedges(patient,control)")``). The log lists which
            label is ``a`` and which is ``b`` and states the direction in words; a
            formula with ``a``/``b`` placeholders also logs a warning.

            Supported formulas:

            * ``y`` -- identity (no-op passthrough)
            * ``mean(y)``, ``median(y)``, ``std(y)``, ``var(y)`` -- summary
              statistic across rows, per parcel
            * ``elemdiff(a,b)`` / ``a-b`` -- elementwise ``a - b`` (dependent,
              requires ``subjects``)
            * ``meandiff(a,b)`` / ``mean(a)-mean(b)`` -- difference of means
            * ``center(a,b)`` / ``a-mean(b)`` -- ``a`` centered on ``b``'s mean
            * ``cohen(a,b)`` -- Cohen's d, independent groups
            * ``pairedcohen(a,b)`` -- paired Cohen's d (d_z), dependent groups
              (requires ``subjects``)
            * ``hedges(a,b)`` -- Hedges' g (bias-corrected Cohen's d)
            * ``zscore(a)`` / ``zscore(a,b)`` -- z-score of ``a`` against itself
              or against reference group ``b``
            * ``rzscore(a)`` / ``rzscore(a,b)`` -- robust (median/MAD) z-score;
              warns if the reference group has few observations (n<20/n<30)
            * ``prc(a,b)`` -- percent change of ``a`` relative to ``b``,
              ``(a-b)/b*100`` (dependent, requires ``subjects``; e.g.
              ``prc(followup,baseline)``)
            * ``logfc(a,b)`` -- log fold-change, ``log(a/b)`` per subject (dependent,
              requires ``subjects``; auto-shifted to stay defined for data that can be
              negative, e.g. already z-scored/residualized)
            * ``centile(a)`` / ``centile(a,b)`` -- percentile rank of ``a``
              within the reference distribution

            ``prc`` and ``logfc`` need data on a positive ratio scale. A warning is
            logged when Y has values <= 0, was z-scored per map
            (``standardize`` containing ``"y"``), or had between-subject covariates
            regressed out (:meth:`clean_y`): the ratios then have no clear meaning;
            ``meandiff``/``elemdiff``/``pairedcohen`` do not need a ratio scale.

            Note: ``"pairedhedges(a,b)"`` (dependent/bias-corrected analogue of
            ``"hedges(a,b)"``) is not implemented -- calling it raises
            ``ValueError``.
        groups : array-like, optional
            2-level grouping vector, one entry per Y row. Required by any formula
            referencing ``a``/``b`` or group labels; not needed for ``y``-only formulas (e.g.
            ``"mean(y)"``). Rows with NaN group labels are dropped with a
            warning.
        subjects : array-like, optional
            Subject/pair identifiers, one per Y row, used to match rows across
            groups ``a``/``b`` for dependent formulas (``elemdiff``, ``pairedcohen``,
            ``prc``, ``logfc``). Each ID must appear exactly once per group. If omitted for a
            dependent formula, matched row order within each group is assumed
            (with a warning).
        Y : DataFrame, optional
            Data to transform. Defaults to the object's own Y data (``self._Y``);
            passing an explicit DataFrame lets this method operate on other data
            (this is how :meth:`transform_z` reuses it for Z).
        Y_name : str, default "Y"
            Cosmetic label used in log messages only (e.g. ``"Z"`` when called
            from :meth:`transform_z`); has no effect on the computation.
        store : bool, default True
            Store the transformed data and the resolved ``groups``/``subjects``
            on the object (so that :meth:`colocalize`, :meth:`get_y`, and
            :meth:`permute` can later default to this transform), and remember it
            as the "last" Y transform for future ``Y_transform=None`` calls.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        NiSpace or pandas.DataFrame
            ``self`` if ``store=True`` (default), else the transformed data: one row per
            aggregate statistic for
            aggregate formulas (e.g. ``hedges``, ``cohen``), or one row per
            subject/map for row-preserving formulas (e.g. ``zscore``,
            ``centile``).
        """
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)
        lgr.info(f"*** NiSpace.transform_{Y_name.lower()}() - {Y_name} transformation and comparison. ***")
        
        ## check if fit was run
        self._check_fit()

        if self._binary_y and Y is None:
            lgr.warning(
                "binary_y=True: transform_y() is not meaningful for binary Y maps. "
                "Binary maps represent a fixed observed contrast and should not be "
                "transformed. Proceeding, but consider whether this is intended."
            )

        ## Y data
        if Y is None:
            _Y = self._Y
        else:
            _Y = Y
        if _Y.shape[0] <= 1:
            lgr.critical_raise(f"For {Y_name} transformation, data has to consist of more than "
                               f"one map ({_Y.shape[0]})!",
                               ValueError)            
        
        ## prepare groups
        if groups is not None:
            groups = np.array(groups).squeeze()
            # check if right length
            if len(groups) != _Y.shape[0]:
                lgr.critical_raise(f"Length of 'groups' ({len(groups)}) does not match length of "
                                   f"{Y_name} data ({_Y.shape[0]})!",
                                   ValueError)
            # drop nans
            groups_nanidc = pd.Series(groups).isnull().values
            groups_nonan = groups[~groups_nanidc]
            if len(groups)!=len(groups_nonan):
                lgr.warning(f"Variable 'group' contains {groups_nanidc.sum()} NaN values. "
                            f"These {Y_name} data will be dropped.")
            # get dummy-coded group variable
            groups_nonan_dummy = np.asarray(_dummy_code_groups(groups_nonan))
            groups_levels = _group_levels(groups_nonan)
            groups_info = ", ".join(
                f"{ab}='{level}' (n={(groups_nonan_dummy == i).sum()})"
                for i, (ab, level) in enumerate(zip("ab", groups_levels))
            )

            # prepare Y
            _Y_nonan = _Y.loc[~groups_nanidc, :]

        else:
            _Y_nonan = _Y
            groups_nanidc, groups_nonan_dummy, groups_levels = None, None, None
            
        ## prepare subjects
        if subjects is not None and groups is not None:
            lgr.info("Subjects vector provided, validating.")
            subjects = np.array(subjects).squeeze()
            if len(subjects) != _Y.shape[0]:
                lgr.critical_raise(f"Length of 'subjects' ({len(subjects)}) does not match length of "
                                   f"{Y_name} data ({_Y.shape[0]})!",
                                   ValueError)
            subjects_nonan = subjects[~groups_nanidc]
            subjects_nonan_num = _num_code_subjects(subjects_nonan)
        else:
            subjects_nonan_num = None
                
        ## prepare formula
        transform = _lower_strip_ws(transform)
        # group labels -> a/b placeholders; the transform is still stored under its own name
        if groups_levels is not None:
            transform_ab, uses_labels = _resolve_group_labels(transform, groups_levels,
                                                              return_used=True)
            transform_desc = _describe_transform(transform_ab, groups_levels)
        else:
            transform_ab, transform_desc = transform, None

        ## apply the transform formula to the Y data
        lgr.info(f"Applying {Y_name} transform '{transform}'"
                 f"{f': {transform_desc}' if transform_desc else ''}.")
        if groups_levels is not None:
            lgr.info(f"Groups: {groups_info}.")
            if transform_desc is not None and not uses_labels:
                # direction depends on the sort order of the labels: make it hard to miss.
                # Example = the reversed formula, written with labels and "-"
                lab = dict(zip("ab", map(str, groups_levels)))
                example = re.sub(r"\b[ab]\b", lambda m: lab["b" if m.group(0) == "a" else "a"],
                                 _normalize_formula(transform_ab)[0]).replace(",", "-")
                (lgr.warning if Y is None else lgr.info)(
                    f"Formula '{transform}' uses placeholders a/b. Use group labels to set the "
                    f"direction explicitly, e.g. '{example}'."
                )
        # get formula interpreter to evaluate string formulas and output dataframes
        apply_transform, dependent = _get_transform_fun(transform_ab, return_df=True,
                                                        return_dependent=True, dtype=self._dtype,
                                                        ignore_nan_warnings=True)
        if groups_nonan_dummy is None and {"a", "b"} & set(_parse_transform_formula(transform_ab)[3]):
            lgr.critical_raise(
                f"Transform '{transform}' compares groups a and b, but no 'groups' were given"
                + (" (and no transform_y() call has set them)." if Y_name == "Z" else "."),
                ValueError)
        # small-sample warnings for reference-group-normed transforms
        if any(t in transform_ab for t in ("rzscore", "rzscores", "centile", "centiles")):
            # reference = last formula argument: b in zscore(a,b), a in zscore(b,a) and zscore(a)
            ref = _parse_transform_formula(transform_ab)[3][-1]
            if groups_nonan_dummy is not None and ref in ("a", "b"):
                n_ref = (groups_nonan_dummy == "ab".index(ref)).sum()
            else:
                n_ref = len(_Y_nonan)
            if "centile" in transform:
                if n_ref < 20:
                    lgr.warning(f"centile: reference group has only n={n_ref} subjects. "
                                f"Percentile ranks are coarse at small n — consider "
                                f"'zscore(a,b)' or, for a single summary map, 'hedges(a,b)'.")
                elif n_ref < 30:
                    lgr.info(f"centile: reference group has n={n_ref} subjects. "
                             f"Percentile ranks may be coarse at this sample size.")
            else:
                if n_ref < 20:
                    lgr.warning(f"rzscore: reference group has only n={n_ref} subjects. "
                                f"MAD-based normalization is unreliable at small n — consider "
                                f"'zscore(a,b)' or, for a single summary map, 'hedges(a,b)'.")
                elif n_ref < 30:
                    lgr.info(f"rzscore: reference group has n={n_ref} subjects. "
                             f"MAD estimates can be variable at this sample size.")
        # ratio transforms need a positive ratio scale
        if _parse_transform_formula(transform_ab)[1] in ("prc(*,*)", "logfc(*,*)"):
            reasons = []
            if Y is None and getattr(self, "_clean_y_between_steps", None):
                reasons.append("between-subject covariates were regressed out (clean_y)")
            if Y is None and isinstance(self._zscore, str) and "y" in self._zscore:
                reasons.append("each map was z-scored (standardize contains 'y')")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if np.nanmin(np.asarray(_Y_nonan, dtype=float)) <= 0:
                    reasons.append(f"{Y_name} has values <= 0")
            if reasons:
                lgr.warning(f"'{transform}' computes ratios, which need data on a positive ratio "
                            f"scale, but {'; '.join(reasons)}. The ratios have no clear meaning "
                            "here; consider 'meandiff', 'elemdiff' or 'pairedcohen'.")
        # dependent comparison but no subjects vector
        if dependent and subjects is None:
            lgr.warning("The transform compares dependent groups (e.g. sessions) but argument "
                        "'subjects' was not provided! Will assume that subjects order is equal in both sessions. To ensure "
                        "results validity, provide a 'subjects' vector.")
            subjects_nonan_num = np.zeros_like(groups_nonan_dummy)
            for g in [0, 1]:
                subjects_nonan_num[groups_nonan_dummy==g] = np.arange((groups_nonan_dummy==g).sum())
        # apply transform
        _Y_trans = apply_transform(y=_Y_nonan, groups=groups_nonan_dummy, subjects=subjects_nonan_num)
        _Y_trans = _Y_trans.astype(self._dtype)
        # test number of columns (= n parcels) of output
        if _Y.shape[1]!=_Y_trans.shape[1]:
            lgr.critical_raise(f"Transformed {Y_name} data of shape {_Y_trans.shape} "
                               f"(assuming {_Y_trans.shape[1]} parcels); "
                               f"this does not fit with input {Y_name} of shape {_Y.shape}!",
                               ValueError)
        
        ## save
        if store:
            # save groups/subjects
            self._groups = groups
            self._groups_nan_idc = groups_nanidc
            self._groups_no_nan = groups_nonan_dummy
            self._groups_levels = groups_levels
            if subjects is not None:
                self._subjects = subjects
            if subjects_nonan_num is not None:
                # also the subject order assumed above for a dependent transform without subjects
                self._subjects_no_nan = subjects_nonan_num
            # save transformed y, and the design it came from (group nulls and
            # compare_within_region() use the groups of each transform, and check that Y did
            # not change since)
            df_str = _get_df_string("ytrans", ytrans=transform)
            self._Y_trans[df_str] = _Y_trans
            if not hasattr(self, "_Y_trans_design"):
                self._Y_trans_design = {}
            self._Y_trans_design[df_str] = {
                "groups_no_nan": groups_nonan_dummy,
                "groups_nan_idc": groups_nanidc,
                "groups_levels": groups_levels,
                "subjects_no_nan": subjects_nonan_num,
                "dependent": dependent,
                "y_hash": _hash_arrays(np.asarray(_Y, dtype=self._dtype)),
            }
            self._set_last(Y_transform=transform)

            ## return
            return self
        return _Y_trans 

    
    # TRANSFORM Z ==================================================================================
    
    def transform_z(self, transform="Y", groups="Y", subjects="Y",
                    replace=True, verbose=None):
        """
        Apply a :meth:`transform_y`-style formula to the object's Z data instead
        of Y. A thin wrapper: internally calls ``transform_y(transform,
        Y=self._Z, Y_name="Z", store=False)``, so the transform is never
        remembered as the "last" Y transform and no per-transform history is
        kept for Z -- ``replace=True`` (the default) simply overwrites ``self``'s
        Z with the result.

        Parameters
        ----------
        transform : str, default "Y"
            Formula string, see :meth:`transform_y` for the full list. Unlike
            ``groups``/``subjects`` below, ``"Y"`` here is **not** a sentinel for
            "reuse the last Y transform" -- it is parsed as a literal formula,
            which normalizes (case-insensitively) to the identity formula, i.e.
            the default is "no transformation", not "whatever transform_y() last
            used".
        groups : array-like or "Y", default "Y"
            Grouping vector for the formula (see :meth:`transform_y`). The
            literal string ``"Y"`` (case-insensitive) is a real sentinel here:
            it reuses whichever ``groups`` vector was set by the last
            :meth:`transform_y` call (or ``None`` if none was set). Any other
            value is passed through unchanged.
        subjects : array-like or "Y", default "Y"
            Subject/pair identifiers for the formula (see :meth:`transform_y`).
            Same ``"Y"``-sentinel mechanism as ``groups``, reusing the last
            :meth:`transform_y` call's ``subjects``.
        replace : bool, default True
            Overwrite ``self`` 's stored Z with the transformed result. If False,
            the transformed data is computed and returned but the object's Z is
            left untouched.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        NiSpace or pandas.DataFrame
            ``self`` if ``replace=True`` (default), else the transformed Z data -- see
            :meth:`transform_y`'s Returns for the row-shape convention (aggregate vs.
            row-preserving formulas).
        """
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)

        # take groups from Y
        if isinstance(groups, str):
            if groups.lower() == "y":
                if hasattr(self, "_groups"):
                    groups = self._groups
                else:
                    groups = None
        
        # take subjects from Y
        if isinstance(subjects, str):
            if subjects.lower() == "y":
                if hasattr(self, "_subjects"):
                    subjects = self._subjects
                else:
                    subjects = None
        
        # apply y transform function to z data
        _Z_trans = self.transform_y(transform, groups=groups, subjects=subjects, Y=self._Z,
                                    Y_name="Z", store=False, verbose=verbose)
        
        # replace z data & return
        if replace:
            self._Z = _Z_trans
            return self
        return _Z_trans
    
    
    # COLOCALIZE ===================================================================================

    def colocalize(self, method=None, X_reduction=None, Y_transform=None, xsea=None,
                   xsea_aggregation_method="mean",
                   regress_z=True, zy_matched=False,
                   X=None, Y=None, Z=None,
                   store=True, n_proc=None, seed=None, verbose=None,
                   dist_mat_kwargs=None,
                   force_dict=False,
                   dominance_max_predictors=_DOMINANCE_MAX_PREDICTORS_DEFAULT,
                   **kwargs):
        """
        Compute colocalization statistics between each X map (or set, if XSEA is
        active) and each Y map, optionally regressing Z out of X and/or Y first.
        This is the core computation step of the NiSpace pipeline, feeding
        :meth:`permute`, :meth:`correct_p`, and ``nispace.diagnostics.regional_influence``/
        ``regional_contribution``.

        Parameters
        ----------
        method : str, optional
            Colocalization method. Defaults to the last method used in
            :meth:`colocalize` (raises if none has ever been set). One of:

            * ``"pearson"`` -- Pearson correlation
            * ``"spearman"`` -- Pearson correlation on ranks. Parcels missing
              (NaN) in either map are dropped and the remaining parcels are
              re-ranked, as in ``scipy.stats.spearmanr(..., nan_policy="omit")``.

            With Z (``NiSpace(z=...)``) and ``regress_z``, ``"pearson"`` and
            ``"spearman"`` give partial (Z regressed from X and Y) or
            semi-partial (from one side) correlations. For ``"spearman"``, Z is
            ranked too (standard partial Spearman). With NaNs, each map is
            ranked and residualized on its own non-missing parcels, not on the
            parcels shared by X, Y and Z, so results can differ slightly from a
            complete-case partial Spearman (e.g. ``pingouin.partial_corr``).
            The method names ``"partialpearson"``/``"partialspearman"`` were
            removed in 0.1.0 (Z regression does not depend on the name).

            Further methods:

            * ``"mi"`` -- mutual information
            * ``"slr"`` -- simple linear regression (one X predictor at a time)
            * ``"mlr"`` -- multiple linear regression (all X maps as joint
              predictors). ``r2`` is well-calibrated for significance testing
              even under correlated predictors, but the per-predictor ``beta``
              is not (see ``"pls"`` below for the same caveat) -- correlated
              predictors share credit for the same explained variance, which
              shrinks each individual ``beta`` and can make ``beta``-based
              significance testing severely underpowered. Use ``beta`` for
              descriptive/interpretive ranking only.
            * ``"dominance"`` -- dominance analysis (partitions R² across
              predictors)
            * ``"pls"`` -- partial least squares regression. Also returns
              ``score_r`` (signed Pearson correlation between the component-1
              latent score and Y -- unlike ``r2``, which is always >= 0, this
              retains sign) and ``weight`` (unit-norm component-1 PLS weight
              vector per X predictor -- the "gene weight" reported in
              imaging-transcriptomics PLS studies), both reflecting component
              1 only regardless of ``n_components``. Both use a **median-vote
              sign convention** (reporting-only -- doesn't affect any
              p-value, which depends on magnitude alone): positive iff the
              *median* per-predictor correlation with Y is positive, i.e.
              "generally, high X corresponds to high Y, and vice versa" (the
              same phenotype-anchored idea GSEA uses to label a gene set
              enriched "positively"/"negatively", rather than an internal
              PCA/PLS solver convention), keeping ``score_r``'s sign
              meaningful and comparable across different XSEA sets/fits. For
              XSEA-style set testing, ``weight`` is nonetheless empirically
              **anti-conservative** (unlike ``mlr``'s ``beta``, which is
              conservative/underpowered) -- it behaves like an aggregated
              per-predictor correlation, not a joint model coefficient, so it
              inherits the naive intercorrelation-driven false-positive
              inflation that ``r2``/``score_r`` avoid. Prefer ``r2``/
              ``score_r`` for significance testing; ``beta``/``weight`` for
              descriptive/interpretive ranking, or for non-XSEA per-map fits
              where no set-level aggregation is involved.
            * ``"pcr"`` -- principal component regression. Also returns
              ``score_r`` (signed Pearson correlation between the first
              principal component's scores and Y, same median-vote sign
              convention as ``"pls"`` above), reflecting component 1 only
              regardless of ``n_components``.
            * ``"lasso"``, ``"ridge"``, ``"elasticnet"`` -- regularized
              regression with spatial (parcel-fold) cross-validation

        X_reduction : str, optional
            Label of a previously computed X dimensionality reduction (see
            :meth:`reduce_x`) to use instead of the raw X data. Defaults to the
            last one used (or the raw X data if none has been used).
        Y_transform : str, optional
            Label of a previously computed Y transform (see :meth:`transform_y`)
            to use instead of the raw Y data. Defaults to the last one used (or
            the raw Y data if none has been used). If this transform has not
            been computed yet, it is run automatically (using ``groups``/
            ``subjects`` from ``**kwargs`` if given) with a warning.
        xsea : bool, optional
            Aggregate X maps into sets before colocalizing (X-Set Enrichment
            Analysis) -- requires X to have a ``"set"`` MultiIndex level.
            Defaults to the last value used. Combined with a correlation
            ``method`` (``"pearson"``/``"spearman"``), this requires Fisher-z
            transformed correlations -- ``r_to_z=False`` in ``**kwargs`` is
            overridden to ``True`` with a warning.
        xsea_aggregation_method : str or None, default "mean"
            How to aggregate per-set colocalization statistics across a set's
            members when ``xsea`` is active: ``"mean"``, ``"median"``,
            ``"absmean"``, ``"absmedian"``, ``"weightedmean"``, or
            ``"weightedabsmean"`` (the weighted variants require a ``"weight"``
            MultiIndex level on X; fall back to unweighted with a warning if
            missing). If ``None``, auto-selects ``"weightedmean"`` when X has a
            ``"weight"`` MultiIndex level, otherwise ``"mean"`` (logged via an
            info message). If an explicit non-``None``, non-weighted method is
            given while X does have a ``"weight"`` level, a warning notes the
            available weights are unused.
        regress_z : bool or {"xy", "x", "y"}, default True
            Regress Z out of X and/or Y before colocalizing (requires Z to have
            been provided at :meth:`fit`; a no-op otherwise). ``True`` means
            ``"xy"``; ``"x"``/``"y"`` regress Z from one side only. If
            :meth:`clean_y` already regressed Z from Y, only X is regressed.
            Defaults to the last value used. A map fully explained by Z
            becomes constant (its residuals would be rounding noise), so its
            correlations are NaN.
        zy_matched : bool, default False
            Treat Z as having one map per Y row (rather than a single/shared Z
            used for every Y row) -- e.g. per-subject nuisance maps matched to
            per-subject Y maps. Z is then regressed from Y only (semi-partial
            correlation). Defaults to the last value used.
        X, Y, Z : array-like or DataFrame, optional
            Explicit data overriding the object's own fitted X/Y/Z (or the
            resolved ``X_reduction``/``Y_transform``). Rarely needed.
        store : bool, default True
            Store the result on the object (accessible via
            :meth:`get_colocalizations`), and remember ``method``,
            ``X_reduction``, ``Y_transform``, ``xsea``, ``regress_z``, and
            ``zy_matched`` as the "last used" settings for subsequent calls with
            unset (``None``) arguments.
        n_proc : int, optional
            Number of parallel processes (one per Y row). Defaults to the value
            set at init.
        seed : int, optional
            Random seed forwarded to the regularized-regression methods'
            cross-validation splitting. Not persisted across calls. Defaults to
            the seed set at init (``NiSpace(seed=...)``) if not given here.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.
        dist_mat_kwargs : dict, optional
            Only used for ``method in {"lasso", "ridge", "elasticnet"}``.
            Recognized keys: ``parcel_tr_te_splits`` (pre-computed spatial CV
            splits), ``euclidean_dist_mat`` (pre-computed distance matrix),
            ``parcel_train_pct`` (default 0.75). Remaining keys are forwarded to
            the internal distance-matrix computation.
        force_dict : bool, default False
            Always return a dict even when the method produces a single
            statistic (e.g. ``"pearson"``'s ``rho``).
        dominance_max_predictors : int, default 20
            Hard cutoff for ``method="dominance"``: it fits ``2**n_predictors - 1``
            models, which becomes computationally infeasible past a modest predictor
            count. Raises ``ValueError`` above this cutoff; override if you have
            verified a larger run is intentional (strongly discouraged above ~25).
        **kwargs
            ``groups``, ``subjects`` : optional
                Forwarded to :meth:`transform_y` if ``Y_transform`` needs to be
                auto-run (see above); unused otherwise.
            ``rank`` : bool, optional
                Rank-transform X (and Y) before colocalizing. Forced True for
                ``"spearman"``; otherwise defaults to
                False. Deliberately *not* resolved from a prior call's setting
                (unlike the parameters above), since inheriting it across a
                ``method`` change would silently mislabel results.

            Other recognized keys are forwarded to the underlying
            colocalization function: ``r_to_z`` (bool, default True -- Fisher-z
            transform correlation coefficients), ``r_equal_one`` (default
            ``"raise"`` -- behavior when a correlation is exactly 1),
            ``adj_r2`` (bool, default True -- adjusted vs. raw R² for
            slr/mlr/dominance/pcr), ``mlr_individual`` (bool, default False --
            compute per-predictor unique-R² contributions for ``"mlr"``),
            ``n_components`` (int, default 2 -- for ``"pls"``/``"pcr"``),
            ``n_neighbors`` (for ``"mi"``), and sklearn ``Lasso``/``Ridge``/
            ``ElasticNet`` keyword arguments for the regularized methods.

        Returns
        -------
        NiSpace, pandas.DataFrame, or dict of pandas.DataFrame
            ``self`` if ``store=True`` (default), else the colocalizations:
            X labels (or set names, if ``xsea``) as columns, Y labels as rows.
            A dict of ``{stat: DataFrame}`` is returned when the method produces
            more than one statistic (e.g. ``"mlr"``) or when ``force_dict=True``.
            For ``method in {"pearson", "spearman"}``, the ``"rho"`` stat is Fisher-z-transformed
            (``numpy.arctanh``) by default (``r_to_z=True`` in ``**kwargs``) --
            it is *not* a raw, bounded [-1, 1] correlation coefficient unless
            ``r_to_z=False`` was passed. The key/column is always named
            ``"rho"`` regardless of this setting, so the scale must be tracked
            separately (e.g. via ``self._coloc_kwargs_by_method[method]
            ["r_to_z"]``) -- every other stat (``"r2"``, ``"mi"``, ``"beta"``,
            ...) is unaffected by ``r_to_z``.
        """
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)
        lgr.info("*** NiSpace.colocalize() - Estimating X & Y colocalizations. ***")
        
        # kwargs
        dist_mat_kwargs = {} if dist_mat_kwargs is None else dict(dist_mat_kwargs)
        
        ## check if fit was run 
        self._check_fit()
        
        ## settings
        n_proc = self._n_proc if n_proc is None else n_proc
        seed = self._seed if seed is None else seed
        dtype = self._dtype

        ## settings
        # NOTE: `rank` is intentionally NOT resolved via _get_last -- unlike X_reduction/
        # Y_transform (which legitimately should persist across calls), rank must default
        # to a function of *this call's* method, not whatever a previous, possibly
        # different-method call last used. Falling back to the stored last value here
        # was a real bug: colocalize(method="pearson") run after colocalize(method=
        # "spearman") would silently inherit rank=True and compute Spearman's correlation
        # while labeling it "pearson".
        rank = kwargs.pop("rank", None)
        method, X_reduction, Y_transform, xsea, zy_matched, regress_z = self._get_last(
            method=method,
            X_reduction=X_reduction,
            Y_transform=Y_transform,
            xsea=xsea,
            zy_matched=zy_matched,
            regress_z=regress_z,
        )
        if method is None:
            coloc_methods = ", ".join(list(_COLOC_METHODS.keys()))
            lgr.critical_raise(f"No colocalization method defined! Supported:\n{coloc_methods}",
                               ValueError)
        else:
            _check_coloc_method(method)
            _check_coloc_kwargs(method, kwargs)
            if dist_mat_kwargs:
                if method not in ("lasso", "ridge", "elasticnet"):
                    lgr.critical_raise(f"'dist_mat_kwargs' is only used by the regularized "
                                       f"methods (lasso, ridge, elasticnet), not '{method}'.",
                                       TypeError)
                _check_kwargs(lgr, dist_mat_kwargs,
                              {"parcel_tr_te_splits", "euclidean_dist_mat", "parcel_train_pct",
                               "centroids", "parc_resample", "force_generate"},
                              "colocalize(dist_mat_kwargs=...)")
            lgr.info(f"Running '{method}' colocalization" + \
                     (f" on '{X_reduction}'-reduced X data" if X_reduction else "") + \
                     (f" with '{Y_transform}' transform" if Y_transform else "") + ".")
        if rank is None:
            rank = False
        if "spearman" in method:
            rank = True

        if self._binary_y and method == "spearman":
            lgr.warning(
                f"binary_y=True: Ranked colocalization method '{method}' is not recommended "
                "for binary Y data. Parcellated binary maps have many tied zeros; rank "
                "transforms degrade sensitivity. Use 'pearson' for an approximate "
                "point-biserial correlation."
            )

        ## get X and Y data (so this function can be run on direct X & Y input data)
        # NOTE: this X/Y/Z resolution block is mirrored (not shared) by
        # nispace/diagnostics.py's _resolve_coloc_data() helper, used by
        # regional_influence()/regional_contribution()/local_colocalization(). Deliberately
        # not unified with that helper -- this block also auto-runs transform_y(), mutates
        # XSEA state, and handles the regularized-regression CV-split branch below, none of
        # which _resolve_coloc_data() needs to reproduce.
        # X
        if X is None:
            if not X_reduction:
                X = self._X
            else:
                with _quiet():
                    X = self.get_x(X_reduction=X_reduction)
        X_arr = np.array(X, dtype=dtype)
        X_weights = None
        if not xsea:
            _warn_maps_in_several_sets(X, "colocalize(xsea=False)")
        if xsea:
            lgr.info("Will perform X-set enrichment analysis (XSEA).")
            if not isinstance(X, pd.DataFrame):
                lgr.critical_raise("XSEA requires X data to be a pandas DataFrame!",
                                   TypeError)
            if not isinstance(X.index, pd.MultiIndex):
                lgr.critical_raise("XSEA requires X data to have a MultiIndex!",
                                   TypeError)
            if "set" not in X.index.names:
                lgr.critical_raise("XSEA requires X data to have a MultiIndex with a 'set' level!",
                                   ValueError)
            if xsea_aggregation_method is None:
                has_weight = "weight" in X.index.names
                xsea_aggregation_method = "weightedmean" if has_weight else "mean"
                lgr.info(f"xsea_aggregation_method=None: X data "
                         f"{'has' if has_weight else 'does not have'} a 'weight' MultiIndex "
                         f"level -- auto-selecting '{xsea_aggregation_method}'.")
            elif "weighted" not in xsea_aggregation_method and "weight" in X.index.names:
                lgr.warning("X data has a 'weight' MultiIndex level, but xsea_aggregation_method="
                            f"'{xsea_aggregation_method}' does not use it! Consider 'weightedmean' "
                            "or 'weightedabsmean' to make use of the weights.")
            if "weighted" in xsea_aggregation_method and "weight" not in X.index.names:
                lgr.warning("Weighted XSEA requires X data to have a MultiIndex with a 'weight' level! "
                            "Will not use weights.")
                xsea_aggregation_method = xsea_aggregation_method.replace("weighted", "")
            X_arr = {set_name: np.array(set_X, dtype=self._dtype) 
                     for set_name, set_X in X.groupby(level="set", sort=False)}
            if "weighted" in xsea_aggregation_method:
                X_weights = {set_name: np.array(set_X.index.get_level_values("weight"), dtype=self._dtype) 
                             for set_name, set_X in X.groupby(level="set", sort=False)}
            set_size_min = X.index.get_level_values('set').value_counts().min()
            lgr.info(f"Using {len(X_arr)} sets with between "
                     f"{set_size_min} and "
                     f"{X.index.get_level_values('set').value_counts().max()} samples. "
                     f"Aggregating within-set colocalizations with: {xsea_aggregation_method}.")
            if set_size_min == 1:
                lgr.warning("At least one set has only 1 member -- its 'aggregated' XSEA statistic "
                            "is just that single map's raw colocalization, not a meaningful enrichment "
                            "score. Consider filtering sets by size (e.g. via 'set_size_range' in "
                            "fetch_reference()).")
            if ("spearman" in method or "pearson" in method):
                if "r_to_z" in kwargs:
                    if kwargs["r_to_z"] is False:
                        lgr.warning("XSEA with correlation colocalization requires Fisher's Z "
                                    "transform! Will set 'r_to_z' = True.")
                        kwargs["r_to_z"] = True
            self._xsea = True
            self._xsea_aggregation_method = xsea_aggregation_method
            
        # Y
        groups = kwargs.pop("groups", None)
        subjects = kwargs.pop("subjects", None)
        if Y is None:
            if not Y_transform:
                Y = self._Y
            else:
                if not self._check_transform(ytrans=Y_transform, raise_error=False):
                    lgr.warning(f"Y transform '{Y_transform}' was not run before. Running now.")
                    self.transform_y(Y_transform, groups, subjects)
                with _quiet():
                    Y = self.get_y(Y_transform=Y_transform)
        Y_arr = np.array(Y, dtype=dtype)

        # Z
        if Z is None:
            Z = self._Z
        # if regress_z is True, we regress Z from X and Y, if None or False, we don't regress Z
        if Z is None or not regress_z:
            regress_z = ""
        elif isinstance(regress_z, (bool, np.bool_)):
            regress_z = "xy"
        if not isinstance(regress_z, str) or set(regress_z) - {"x", "y"}:
            lgr.critical_raise(f"regress_z must be True, False, 'xy', 'x' or 'y', got "
                               f"{regress_z!r}.", ValueError)
        # if zy_matched is True, we regress each Z from each Y, we cannot regress from X in that case
        if regress_z and zy_matched:
            if Z.shape[0] != Y_arr.shape[0]:
                lgr.critical_raise(f"zy_matched=True regresses the i-th Z map from the i-th Y map: "
                                   f"got {Z.shape[0]} Z maps for {Y_arr.shape[0]} Y maps.",
                                   ValueError)
            else:
                regress_z = "y"
        # if regression was performed in .clean_y(), we avoid to touch y again
        if hasattr(self, "_clean_y_z"):
            lgr.warning(f"It seems, Z-from-Y-regression was performed before. "
                        f"{'Will only perform Z-from-X-regression.' if regress_z else 'Skipping regression.'}")
            regress_z = regress_z.replace("y", "")
        # if regress_z is still not False, we proceed
        Z_arr = np.array(Z, dtype=dtype) if regress_z else None
        # standard partial Spearman correlation ranks X, Y, AND Z before partial-
        # correlating (not just X/Y) -- without this, Z stays on its raw scale while
        # X/Y are ranked, giving a materially different (non-standard) result whenever
        # Z's distribution isn't already rank-equivalent to raw (e.g. skewed Z).
        if rank and Z_arr is not None:
            Z_arr = rank2d(Z_arr.T).T
            
        ## Preranking and regression
        if rank or regress_z:
            if rank:
                lgr.info("Pre-ranking X and Y data.")
            if regress_z:
                lgr.info(f"Regressing {Z_arr.shape[0]} {'Y-matched ' if zy_matched else ''}Z maps from "
                         f"{regress_z.upper()} data.")
            # X
            X_arr = _rank_regress(
                arr=X_arr, 
                rank=rank, 
                regress="x" in regress_z, 
                z=Z_arr, 
                zy_matched=zy_matched, 
                verbose=verbose
            )
            # Y
            Y_arr = _rank_regress(
                arr=Y_arr,
                rank=rank,
                regress="y" in regress_z,
                z=Z_arr,
                zy_matched=zy_matched,
                verbose=verbose
            )

        ## guard against statistically-degenerate/computationally-infeasible predictor
        # counts for the multivariate methods -- independent of rank/regress_z above,
        # checked once against the observed (post-reduction) shapes since it's a
        # property of n_predictors vs. n_obs, not of any specific permutation
        if method in ("mlr", "dominance", "pcr", "pls"):
            _n_predictors_check = (max(a.shape[0] for a in X_arr.values())
                                   if isinstance(X_arr, dict) else X_arr.shape[0])
            _check_predictor_count(
                method, _n_predictors_check, int(self._no_nan.sum()),
                dominance_max_predictors=dominance_max_predictors,
            )

        ## special case regularized regression: we need euclidean distance matrices
        parcel_tr_te_splits, parcel_train_pct = None, None
        if (method in ["lasso", "ridge", "elasticnet"]):
            
            parcel_tr_te_splits = dist_mat_kwargs.pop("parcel_tr_te_splits", None)
            euclidean_dist_mat = dist_mat_kwargs.pop("euclidean_dist_mat", None)
            parcel_train_pct = dist_mat_kwargs.pop("parcel_train_pct", 0.75)
            
            if parcel_tr_te_splits is None:
                lgr.info("Fetching euclidean distance matrix for regularized regression "
                         "colocalization with n(parcel)-fold CV.")
                
                if self._zscore:
                    lgr.warning("Input data was Z-standardized, which might lead to leakage in CV!")
                
                if euclidean_dist_mat is None:
                    euclidean_dist_mat = self._get_dist_mat(
                        dist_mat_type="cv", 
                        n_proc=n_proc,
                        **dist_mat_kwargs
                    )
                    
                if any([s in (self._parc._space or "").lower() for s in ["mni", "fsa"]]):
                    lgr.info("Calculating distance-dependent parcel splits.")
                    parcel_tr_te_splits = _get_dist_dep_splits(
                        dist_mat=euclidean_dist_mat[np.ix_(self._no_nan, self._no_nan)],
                        train_pct=parcel_train_pct
                    )
                else:
                    lgr.warning("Calculating random parcel splits as parcellation space not supported.")
                    parcel_tr_te_splits = _get_rand_splits(
                        n_obs=int(self._no_nan.sum()),
                        train_pct=parcel_train_pct,
                        seed=seed
                    )

        # save colocalization settings
        self._coloc_kwargs = dict(
            xsea=xsea,
            xsea_method=xsea_aggregation_method,
            parcel_train_pct=parcel_train_pct,
            parcel_tr_te_splits=parcel_tr_te_splits,
            parcel_mask_regularized=self._no_nan.copy(),
            # pairwise re-ranking for Spearman with mismatched NaNs: only valid while X and Y
            # are plain ranks, i.e. not Z-residualized (see _get_colocalize_fun)
            rerank=bool(rank) and not regress_z,
            **kwargs
        )
        if self._x_with_self:
            self._coloc_kwargs["r_equal_one"] = np.nan
        
        ## get function to perform colocalization for one y vector/row (= per subject), needed for parallelization
        _y_colocalize = _get_colocalize_fun(
            method=method,
            seed=seed, 
            verbose=verbose, 
            dtype=dtype, 
            **self._coloc_kwargs
        )

        ## run actual prediction using joblib.Parallel
        _colocs_list = Parallel(n_jobs=n_proc)(
            delayed(_y_colocalize)(X_arr, Y_arr[i_y, :], X_weights) \
                for i_y in tqdm(
                    range(Y.shape[0]), 
                    desc=f"Colocalizing ({method}, {n_proc} proc)", 
                    disable=not verbose
                )
        )
        
        ## sort output with helper function, return as df
        _colocs = _sort_colocs(
            method=method, 
            xsea=xsea,
            y_colocs_list=_colocs_list, 
            n_X=len(X_arr),
            n_Y=Y.shape[0],
            return_df=True, 
            labs_X=X.index if not xsea else X_arr.keys(), 
            labs_Y=Y.index, 
            #n_components=n_components,
            dtype=dtype
        )
        
        ## store & return
        if store:
            # save output
            for stat in _colocs:
                df_str = _get_df_string("coloc", xdimred=X_reduction, ytrans=Y_transform, 
                                        method=method, stat=stat, xsea=xsea)
                self._colocs[df_str] = _colocs[stat]
            # save coloc. function
            self._colocs_fun[method] = _y_colocalize
            # save per-method settings (needed by diagnostics.regional_influence(), which --
            # unlike permute() -- can't rely solely on the closure since it does its own math
            # rather than calling _y_colocalize). rank/regress_z/zy_matched are the fully
            # *resolved* values (post the clean_y/zy_matched/zy_matched-mismatch
            # branches above) -- diagnostics.regional_influence() reads them back verbatim
            # rather than re-deriving them, since re-deriving independently is exactly what
            # caused the rank staleness bug fixed above.
            self._coloc_kwargs_by_method[method] = self._coloc_kwargs.copy()
            self._coloc_kwargs_by_method[method]["rank"] = rank
            self._coloc_kwargs_by_method[method]["regress_z"] = regress_z
            self._coloc_kwargs_by_method[method]["zy_matched"] = zy_matched
            # seed is kept separately (consumers pass seed= next to these kwargs); together
            # with the kwargs it lets _build_colocs_fun() rebuild the closure after unpickling
            self._coloc_seed_by_method[method] = seed
            # save last settings
            self._set_last(
                method=method,
                X_reduction=X_reduction,
                Y_transform=Y_transform,
                xsea=xsea,
                rank=rank,
                zy_matched=zy_matched,
                regress_z=regress_z,
            )
            
            ## return
            return self

        # return dict of dfs
        if force_dict or len(_colocs) > 1:
            return _colocs
        else:
            return _colocs[list(_colocs.keys())[0]]


    # CORRELATE WITHIN REGION ======================================================================

    def correlate_within_region(self, X=None, Y=None, method="pearson",
                                X_reduction=None, Y_transform=None,
                                n_perm=1000, seed=None, r_to_z=True, store=True, verbose=None):
        """
        Per-parcel, across-subject correlation between X and Y -- the transpose
        of :meth:`colocalize` (which correlates across parcels, within a
        subject/map). For each parcel independently: do maps with a higher X
        value at this parcel also have a higher Y value at this parcel, across
        the set of X/Y maps (e.g. subjects)?

        By default, operates on the object's stored X/Y (via :meth:`get_x`/
        :meth:`get_y`, respecting ``X_reduction``/``Y_transform``). Pass ``X``/
        ``Y`` directly to override with different data -- including a 1D,
        subject-length vector (e.g. an external covariate like age), which is
        broadcast against every parcel of the other (2D) side.

        If the object's stored X/Y is used (not overridden) and was
        constructed with ``standardize`` including ``"x"``/``"y"``, a warning
        is raised: that z-scores each *map* across its own parcels, which is
        the right normalization for :meth:`colocalize`'s across-parcel axis,
        but distorts the across-subject axis this method actually correlates
        along (each map/subject would get its own rescaling before the
        per-parcel comparison).

        A binary (two-level, e.g. 0/1) 1D vector is a common special case of
        this: with ``method="pearson"``, the per-parcel ``rho`` is exactly the
        point-biserial correlation, which converts deterministically to the
        classic pooled-variance (Student's) two-sample t-statistic via
        ``t = rho * sqrt((n-2)/(1-rho**2))`` -- so it recovers the same
        per-parcel effect ranking as an independent-samples t-test. The
        default permutation null (subject/group-label pairing shuffled, group
        sizes preserved since the labels themselves aren't resampled) is
        exactly the classical nonparametric permutation test for two
        independent samples -- valid without the normality/equal-variance
        assumptions the parametric t-test needs, since it only relies on
        exchangeability under the true null. Combined with ``maxT``/
        ``step_maxT`` (see :meth:`get_within_region_correlations`), this gives
        a mass-univariate, FWER-controlled group-difference test per parcel --
        distinct from :meth:`transform_y`'s ``hedges(a,b)``/:meth:`colocalize`
        route, which tests whether the *shape* of a group-difference map
        matches other maps, not per-parcel significance of the difference
        itself. Note that ``rho``'s sign depends on which group is coded
        higher.

        The null distribution is built by permuting map/subject identity
        (which X row pairs with which Y row) -- not a spatial/spin null, since
        parcels are not the resampled axis here. The same permutation is
        applied consistently across all parcels within one iteration, which is
        what makes maxT-style FWER correction (via
        :meth:`get_within_region_correlations`) valid.

        Parameters
        ----------
        X, Y : array-like, DataFrame, Series, or None
            Override data. 2D input must be shape (n_subjects, n_parcels); 1D
            input must be length n_subjects (broadcast across parcels). A
            (n_subjects, 1) 2D input (e.g. a single-column DataFrame) is
            treated the same as 1D. At least one of the (possibly-defaulted)
            X/Y must be 2D with more than one column. Defaults (``None``) to
            the object's stored ``get_x()``/``get_y()`` output.
        method : {"pearson", "spearman"}, default "pearson"
        X_reduction : str, optional
            Which stored X reduction to use when ``X`` is not given directly
            (see :meth:`reduce_x`). Defaults to the last one used, or raw X.
        Y_transform : str, optional
            Which stored Y transform to use when ``Y`` is not given directly
            (see :meth:`transform_y`). Defaults to the last one used, or raw Y.
        n_perm : int, default 1000
            Number of map/subject-identity permutations for the null. 0/None
            skips the null (rho only, no p-values).
        seed : int, optional
            Defaults to the seed set at init (``NiSpace(seed=...)``).
        r_to_z : bool, default True
            Fisher-z-transform (``numpy.arctanh``) the returned/stored ``rho``
            (and its null) -- **to align with the rest of the toolbox's
            convention** (:meth:`colocalize`'s own ``r_to_z=True`` default):
            a correlation coefficient computed anywhere in NiSpace is on the
            same scale by default, whether or not it ever gets aggregated.
            This does not change any p-value (the comparison is invariant to
            this monotonic transform) -- it only changes the scale ``"stat"``
            itself is expressed on. :meth:`get_within_region_correlations_omnibus`
            transparently accounts for this scale when averaging across
            parcels, regardless of what ``r_to_z`` was used here.
        store : bool, default True
            Store the result (accessible via :meth:`get_within_region_correlations`)
            and remember these settings as "last used".
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        NiSpace or pandas.DataFrame
            ``self`` if ``store=True`` (default), else the observed
            per-parcel correlation as a one-row DataFrame.
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:
            lgr.info("*** NiSpace.correlate_within_region() - per-parcel, across-subject correlation. ***")

            self._check_fit()
            seed = seed if seed is not None else self._seed

            if method not in _CWR_METHODS:
                lgr.critical_raise(f"'method' must be one of {_CWR_METHODS}, got '{method}'!",
                                   ValueError)

            # resolve X: explicit override, or the object's stored X
            if X is None:
                if "x" in self._zscore:
                    lgr.warning(
                        "X was Z-standardized (standardize='...x...'), which z-scores each map "
                        "across parcels -- correlate_within_region() correlates across maps/"
                        "subjects instead, so this rescales each one differently before that "
                        "comparison and distorts the result. Consider NiSpace(standardize=...) "
                        "without 'x', or pass a raw X= override here."
                    )
                with _quiet():
                    X_df = self.get_x(X_reduction=X_reduction)
                x_arr, x_index, x_columns = X_df.values, X_df.index, X_df.columns
            else:
                x_arr = np.asarray(X.values if isinstance(X, (pd.Series, pd.DataFrame)) else X,
                                   dtype=float)
                x_index = X.index if isinstance(X, (pd.Series, pd.DataFrame)) else None
                x_columns = X.columns if isinstance(X, pd.DataFrame) else None

            # resolve Y: explicit override, or the object's stored Y
            if Y is None:
                if "y" in self._zscore:
                    lgr.warning(
                        "Y was Z-standardized (standardize='...y...'), which z-scores each map "
                        "across parcels -- correlate_within_region() correlates across maps/"
                        "subjects instead, so this rescales each one differently before that "
                        "comparison and distorts the result. Consider NiSpace(standardize=...) "
                        "without 'y', or pass a raw Y= override here."
                    )
                with _quiet():
                    Y_df = self.get_y(Y_transform=Y_transform)
                y_arr, y_index, y_columns = Y_df.values, Y_df.index, Y_df.columns
            else:
                y_arr = np.asarray(Y.values if isinstance(Y, (pd.Series, pd.DataFrame)) else Y,
                                   dtype=float)
                y_index = Y.index if isinstance(Y, (pd.Series, pd.DataFrame)) else None
                y_columns = Y.columns if isinstance(Y, pd.DataFrame) else None

            # subject/map alignment: index-based when available, else positional (with a warning)
            if x_arr.shape[0] != y_arr.shape[0]:
                lgr.critical_raise(f"X has {x_arr.shape[0]} subjects/maps, Y has {y_arr.shape[0]} "
                                   "-- counts must match.",
                                   ValueError)
            if x_index is not None and y_index is not None:
                if list(x_index) != list(y_index):
                    lgr.warning("X and Y subject/map labels do not match. Pairing is done "
                                "positionally (same row order assumed for X and Y).")
            else:
                lgr.warning("X and/or Y has no subject/map index; assuming positional order "
                            "matches (same row order for X and Y).")

            parcel_labels = x_columns if x_columns is not None else y_columns

            rho, null = correlate_within_region_core(x_arr, y_arr, method=method, n_perm=n_perm,
                                                      seed=seed, r_to_z=r_to_z)

            if parcel_labels is None:
                parcel_labels = [f"parcel{i}" for i in range(len(rho))]
            _rho_df = pd.DataFrame([rho], index=[method], columns=parcel_labels, dtype=self._dtype)

            if store:
                X_reduction, Y_transform = self._get_last(X_reduction=X_reduction,
                                                           Y_transform=Y_transform)
                _key = _get_df_string("corrwithin", xdimred=X_reduction, ytrans=Y_transform,
                                      method=method)
                self._corr_within[_key] = _rho_df
                if null is not None:
                    self._nulls.setdefault("corr_within", {})[_key] = {
                        "null_dist": null,
                        "n_perm": n_perm,
                        "seed": seed,
                        "r_to_z": r_to_z,
                    }
                    p = _cwr_null_p(rho, null)
                    self._p_corr_within[_key] = pd.DataFrame([p], index=[method],
                                                             columns=parcel_labels, dtype=self._dtype)
                else:
                    # avoid stale p/null from a prior call under the same key (same
                    # xdimred/ytrans/method) contaminating a fresh n_perm=0 result
                    self._p_corr_within.pop(_key, None)
                    self._nulls.get("corr_within", {}).pop(_key, None)
                self._set_last(cwr_method=method, X_reduction=X_reduction, Y_transform=Y_transform)

                return self
            return _rho_df

    # ----------------------------------------------------------------------------------------------

    def get_within_region_correlations(self, method=None, mc_method="step_maxT",
                                    X_reduction=None, Y_transform=None, verbose=None):
        """
        Retrieve per-parcel, across-subject correlation results from
        :meth:`correlate_within_region`, optionally multiple-comparison
        corrected across parcels. See :meth:`get_within_region_correlations_omnibus`
        for a single global test across all parcels instead of one p-value per
        parcel.

        Parameters
        ----------
        method : {"pearson", "spearman"}, optional
            Defaults to the last one used.
        mc_method : {"fdr_bh", "bonferroni", "holm", "maxT", "step_maxT"}, optional
            Multiple-comparison correction across parcels. Defaults to
            ``"step_maxT"`` -- the recommended, proven-calibrated choice (see
            below and ``bench5-1_region_correlation_fpr.ipynb``); pass
            ``None`` explicitly to get uncorrected results only
            (``"p_corr"`` then stays ``None``). Requires
            :meth:`correlate_within_region` to have been run with
            ``n_perm > 0`` -- raises ``KeyError`` otherwise, including under
            this default, since silently falling back to uncorrected results
            would hide that no null was ever computed. Unlike :meth:`correct_p`
            (which is specific to :meth:`colocalize` results), this dispatches
            directly to the underlying ``nispace.stats.misc`` primitives.

            ``"maxT"``/``"step_maxT"`` (:cite:`westfall1993`) control the
            family-wise error rate using the *same* subject-permutation null
            already generated by :meth:`correlate_within_region` (requires
            ``n_perm > 0`` there): for each permutation, the **maximum**
            ``|rho|`` across *all* parcels is taken, giving one "how extreme
            can the single most extreme parcel get under H0" draw per
            permutation. A parcel's corrected p-value is the fraction of
            these per-permutation maxima that meet or exceed its own
            observed ``|rho|``. Because the max is taken jointly across
            parcels within each permutation, whatever correlation exists
            between parcels' test statistics (e.g. from spatial
            autocorrelation in X/Y) is preserved automatically -- no
            independence assumption is made, unlike ``"bonferroni"``/
            ``"fdr_bh"``. ``"step_maxT"`` refines this by excluding
            already-more-extreme parcels from the max at each step, which
            can reject more parcels than plain ``"maxT"`` when several true
            effects are present -- but the two are mathematically identical
            on whether *any* parcel is rejected (both reduce to the same
            top-ranked-parcel computation).

            ``"meff"`` (Sidak correction via an effective-number-of-
            independent-tests estimate) is **not supported** here: it needs
            a parcel-parcel correlation matrix estimated from only
            ``n_subjects`` observations, typically far fewer than
            ``n_parcels`` for this method, which badly underestimates true
            dimensionality and is anti-conservative (see
            ``bench5-1_region_correlation_fpr.ipynb``). Use ``"maxT"``/
            ``"step_maxT"`` instead.
        X_reduction, Y_transform : str, optional
            Which stored X/Y to have used. Defaults to the last one used.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        dict
            ``{"stat_type": "rho", "mc_method": mc_method, "stat": DataFrame,
            "p": DataFrame or None, "p_corr": DataFrame or None}``. ``"p"`` is
            ``None`` if :meth:`correlate_within_region` was run with
            ``n_perm=0``; ``"p_corr"`` is ``None`` unless ``mc_method`` is
            given. ``"stat"`` is on whatever scale that call's own ``r_to_z``
            produced (Fisher-z by default, as of that method's own default) --
            same key name (``"rho"``) either way, see :meth:`correlate_within_region`.
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:

            cwr_method, X_reduction, Y_transform = self._get_last(
                cwr_method=method, X_reduction=X_reduction, Y_transform=Y_transform
            )
            _key = _get_df_string("corrwithin", xdimred=X_reduction, ytrans=Y_transform,
                                  method=cwr_method)

            try:
                rho_df = self._corr_within[_key]
            except KeyError:
                available = "\n".join(list(self._corr_within.keys()))
                lgr.critical_raise(
                    f"No correlate_within_region result for method='{cwr_method}', "
                    f"X_reduction='{X_reduction}', Y_transform='{Y_transform}'. Did you run "
                    f"NiSpace.correlate_within_region()? Available:\n{available}",
                    KeyError
                )

            has_p = _key in self._p_corr_within
            if mc_method is not None and not has_p:
                lgr.critical_raise(
                    f"No p-values stored for '{_key}' -- 'mc_method' requires n_perm > 0 to "
                    "have been used in correlate_within_region().",
                    KeyError
                )

            p_df, p_corr_df = None, None
            if has_p:
                p_df = self._p_corr_within[_key]

                if mc_method is not None:
                    if mc_method in ("maxT", "step_maxT"):
                        null_entry = self._nulls.get("corr_within", {}).get(_key)
                        if null_entry is None:
                            lgr.critical_raise(
                                f"No null distribution stored for '{_key}' -- maxT/step_maxT "
                                "correction requires n_perm > 0 in correlate_within_region().",
                                KeyError
                            )
                        null_dist = null_entry["null_dist"]  # (n_perm, n_parcels)
                        # shared family machinery on |rho| (tail="two"): augmented
                        # (c + 1) / (n_perm + 1) counts; a parcel with no observed rho (entirely
                        # missing data) is excluded from the family and gets NaN; sporadic NaN
                        # null values never win the max; p_raw floors the result (the raw p
                        # drops a column's NaN null values, so its denominator can be smaller)
                        # BEFORE the step-down cumulative max
                        fn = maxT_correction if mc_method == "maxT" else step_maxT_correction
                        p_corr, _ = fn(
                            np.asarray(rho_df.values, dtype=float),
                            [{"rho": null_dist[b][np.newaxis, :]} for b in range(null_dist.shape[0])],
                            stat="rho", tail="two", how="r",
                            p_raw=np.asarray(p_df.values, dtype=float),
                        )
                        p_corr = np.asarray(p_corr)[0]
                        p_corr_df = pd.DataFrame([p_corr], index=p_df.index, columns=p_df.columns,
                                                 dtype=self._dtype)

                    elif mc_method == "meff":
                        # Deliberately unsupported here, not just unimplemented: with
                        # n_subjects typically far fewer than n_parcels, the parcel-parcel
                        # correlation matrix meff needs is rank-deficient (rank capped at
                        # n_subjects-1 regardless of orientation), so meff badly
                        # underestimates true effective dimensionality and gives an
                        # anti-conservative (too liberal) correction -- confirmed empirically
                        # across n_subjects=10-100 in bench5-1_region_correlation_fpr.ipynb
                        # (FWER 11-55% at nominal alpha=0.05, never converging to nominal in
                        # that range). 'maxT'/'step_maxT' have the same n_perm>0 prerequisite
                        # and are proven well-calibrated -- use those instead.
                        lgr.critical_raise(
                            "'meff' correction is not supported for correlate_within_region() -- "
                            "it is anti-conservative (too liberal) whenever n_subjects is far "
                            "fewer than n_parcels, which is the typical regime for this method. "
                            "Use 'maxT' or 'step_maxT' instead (same n_perm>0 prerequisite, "
                            "proven well-calibrated across n_subjects=10-100 -- see "
                            "bench5-1_region_correlation_fpr.ipynb).",
                            ValueError
                        )

                    else:
                        # alpha only affects the reject mask (not returned here, see
                        # get_within_region_correlations_omnibus discussion), not the
                        # corrected p-values themselves for fdr_bh/bonferroni/holm.
                        # statsmodels.multipletests NaNs out EVERY output the moment a
                        # single input p is NaN (a missing parcel), not just that
                        # parcel's own -- mask out before calling it, reinsert after
                        p_vals = p_df.values[0]
                        nan_mask = np.isnan(p_vals)
                        p_corr_vals = np.full(p_vals.shape, np.nan)
                        if not nan_mask.all():
                            p_corr_valid, _ = mc_correction(p_vals[~nan_mask], alpha=0.05,
                                                            method=mc_method, dtype=self._dtype)
                            p_corr_vals[~nan_mask] = p_corr_valid
                        p_corr_df = pd.DataFrame([p_corr_vals], index=p_df.index, columns=p_df.columns,
                                                 dtype=self._dtype)

            out = {"stat_type": "rho", "mc_method": mc_method, "stat": rho_df, "p": p_df,
                   "p_corr": p_corr_df}

            lgr.info(f"Returning correlate_within_region results: \n"
                     f"{print_arg_pairs(method=cwr_method, X_reduction=X_reduction, Y_transform=Y_transform, mc_method=mc_method)}")

            return out

    # ----------------------------------------------------------------------------------------------

    def get_within_region_correlations_omnibus(self, omnibus_stat="absrho", method=None,
                                             X_reduction=None, Y_transform=None, verbose=None):
        """
        Single global test from :meth:`correlate_within_region`: "are region
        values more correlated between X and Y, on average across all
        parcels, than expected by chance?" -- one p-value for the whole
        analysis, as opposed to :meth:`get_within_region_correlations`'s one
        p-value per parcel.

        Reuses the same subject-permutation null already generated by
        :meth:`correlate_within_region` (requires ``n_perm > 0`` there):
        ``omnibus_stat`` aggregates the per-parcel ``rho`` into one number,
        and the same aggregation is applied to each permutation's per-parcel
        null to build a null distribution of that one number, against which
        the observed aggregate is compared (same floor-clipped empirical
        p-value convention as :meth:`get_within_region_correlations`'s raw
        p).

        Parameters
        ----------
        omnibus_stat : {"rho", "absrho", "rho2"}, default "absrho"
            How to aggregate the per-parcel ``rho`` values into one number.

            - ``"rho"`` -- signed mean, computed via Fisher-z averaging (each
              parcel's rho is z-transformed, averaged, then converted back to
              a correlation -- never a raw arithmetic mean of bounded rho
              values, which is downward-biased for larger ``|rho|``; standard
              meta-analytic combination). Most powerful if you expect a
              consistent-direction relationship across parcels (mirrors
              :meth:`paired_colocalization`'s ``pooled_p="mean"``, which pools
              on the same Fisher-z scale by default), but a
              sign-heterogeneous true effect (positive in some regions,
              negative in others) can cancel out and hide it.
            - ``"absrho"`` (default) -- mean absolute value. Robust to
              sign-heterogeneity; matches the ``|rho|`` convention already
              used by ``"maxT"``/``"step_maxT"`` in
              :meth:`get_within_region_correlations`.
            - ``"rho2"`` -- mean squared value ("average variance
              explained"). More powerful than ``"absrho"`` when the true
              effect is concentrated in a few strongly-correlated parcels
              rather than spread thinly across most of them, at the cost of
              being more sensitive to a single outlier parcel.
        method : {"pearson", "spearman"}, optional
            Defaults to the last one used.
        X_reduction, Y_transform : str, optional
            Which stored X/Y to have used. Defaults to the last one used.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        dict
            ``{"stat_type": omnibus_stat, "stat": float, "p": float}``.

        Raises
        ------
        KeyError
            If the requested combination was never computed, or was computed
            with ``n_perm=0`` (no null to test the omnibus statistic
            against).
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:

            if omnibus_stat not in _CWR_OMNIBUS_STATS:
                lgr.critical_raise(
                    f"'omnibus_stat' must be one of {_CWR_OMNIBUS_STATS}, got '{omnibus_stat}'.",
                    ValueError
                )

            cwr_method, X_reduction, Y_transform = self._get_last(
                cwr_method=method, X_reduction=X_reduction, Y_transform=Y_transform
            )
            _key = _get_df_string("corrwithin", xdimred=X_reduction, ytrans=Y_transform,
                                  method=cwr_method)

            try:
                rho_df = self._corr_within[_key]
            except KeyError:
                available = "\n".join(list(self._corr_within.keys()))
                lgr.critical_raise(
                    f"No correlate_within_region result for method='{cwr_method}', "
                    f"X_reduction='{X_reduction}', Y_transform='{Y_transform}'. Did you run "
                    f"NiSpace.correlate_within_region()? Available:\n{available}",
                    KeyError
                )

            null_entry = self._nulls.get("corr_within", {}).get(_key)
            if null_entry is None:
                lgr.critical_raise(
                    f"No null distribution stored for '{_key}' -- the omnibus test requires "
                    "n_perm > 0 in correlate_within_region().",
                    KeyError
                )

            # rho_df/null_dist are already Fisher-z whenever correlate_within_region()'s own
            # r_to_z was True (its default) -- _cwr_omnibus_aggregate normalizes back to raw
            # rho internally either way, so this is correct regardless of that setting
            _already_z = null_entry.get("r_to_z", True)
            stat_obs = _cwr_omnibus_aggregate(rho_df.values[0], omnibus_stat, already_z=_already_z)
            null_agg = _cwr_omnibus_aggregate(null_entry["null_dist"], omnibus_stat, already_z=_already_z)
            p = _cwr_null_p(np.array([stat_obs]), null_agg[:, np.newaxis])[0]

            out = {"stat_type": omnibus_stat, "stat": float(stat_obs), "p": float(p)}

            lgr.info(f"Returning correlate_within_region omnibus test: \n"
                     f"{print_arg_pairs(method=cwr_method, X_reduction=X_reduction, Y_transform=Y_transform, omnibus_stat=omnibus_stat)}")

            return out

    # ----------------------------------------------------------------------------------------------

    def compare_within_region(self, Y_transform=None, n_perm=None, p_tails="two", n_proc=None,
                              seed=None, memmap_path=None, groups_strategy=None,
                              groups_dependent=None, store=True, verbose=None,
                              groups_paired=None):
        """
        Per-parcel group comparison: does each parcel differ between two groups or two
        sessions? A mass-univariate permutation test -- the equivalent of a t-test, or with
        covariates an ANCOVA, in every parcel -- run on the Y data before, or without, any
        colocalization.

        The statistic is the Y transform (see :meth:`transform_y`), e.g. Hedges' g for
        ``"hedges(patient,control)"`` or the paired Cohen's d (dependent groups) for
        ``"pairedcohen(post,pre)"``. Transforms that give one map per subject (e.g.
        ``"zscore(patient,control)"``, ``"centile(a,b)"``, ``"elemdiff(post,pre)"``,
        ``"prc(post,pre)"``) are averaged across subjects: the mean z-score of the patients
        relative to the controls, the mean change, and so on. The log names the tested
        statistic.

        **Null model.** The p-values come from the group-permutation null maps that
        :meth:`permute` with ``what="groups"`` also uses: the transform is recomputed
        after shuffling group labels (independent groups) or swapping sessions within
        subjects (dependent groups). Both methods share one cache, so after
        ``permute(what="groups")`` -- or a :func:`~nispace.workflows.group_colocalization`
        run -- no new permutations are needed, and vice versa. Without covariates this is the
        classical two-sample (or paired-samples) permutation test; with Hedges' g or Cohen's d it
        gives the same per-parcel p-values as a permutation test on Student's t.

        **Covariates.** If between-subject covariates were regressed out with
        :meth:`clean_y`, the Freedman-Lane procedure is used
        :cite:`freedman1983,anderson1999,winkler2014`: the residuals of the covariates-only
        model are permuted, the fitted values added back, the covariate regression repeated
        and the transform recomputed with the original labels. Shuffling labels on the
        cleaned data instead gives too small p-values whenever the covariates are associated
        with group. In dependent designs, covariates that are constant within subjects (e.g.
        sex, baseline age) drop out of the comparison; covariates that change between
        sessions (e.g. head motion) are accounted for. Data harmonized before NiSpace (e.g.
        with ComBat) is treated as given: if site is associated with group, pass the site as
        a covariate too.

        Multiple-comparison correction across parcels is applied by
        :meth:`get_within_region_comparisons` (default ``"step_minP"``).

        Do not use the significant parcels to select the data for a later colocalization
        analysis (circular analysis). A colocalization does not need significant parcels:
        it tests the spatial pattern of the whole map.

        Parameters
        ----------
        Y_transform : str, optional
            A two-group or two-session transform (see :meth:`transform_y`). Defaults to the
            last one used. Transforms without a group comparison (e.g. ``"mean(y)"``) and
            transforms of one group relative to itself (``"zscore(a)"``, ``"centile(a)"``)
            raise an error; one-sample tests are not supported yet.
        n_perm : int, optional
            Number of permutations. ``None`` (default): the number of cached group
            permutations if they match this transform and design, else 10000 (the default of
            :meth:`permute`, so a later :meth:`permute` reuses them). With many parcels,
            family-wise corrections need many permutations (the smallest attainable corrected
            p-value is logged as a warning when it can't reach 0.05).
        p_tails : {"two", "upper", "lower"}, default "two"
            Sidedness. "upper": the statistic is larger than expected (e.g. ``a > b`` for
            ``hedges(a,b)``).
        n_proc : int, optional
            Number of parallel processes. Defaults to the value set at init.
        seed : int, optional
            Random seed. Defaults to the seed set at init. Cached permutations are reused for
            any seed unless one is given here.
        memmap_path : str, Path, or True, optional
            Keep newly generated null maps on disk (see :meth:`permute`).
        groups_strategy : str, optional
            Permutation strategy, as in :meth:`permute`: ``"shuffle"`` (default),
            ``"proportional"``, or ``"draw"``. With covariates, only ``"shuffle"`` is
            supported.
        groups_dependent : bool or "auto", optional
            Dependent groups (sessions of the same subjects), as in :meth:`permute`.
            Default ``"auto"``.
        store : bool, default True
            Store the results (see :meth:`get_within_region_comparisons`).
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.
        groups_paired : bool, optional
            Deprecated alias of ``groups_dependent``, removed in NiSpace 0.2.0.

        Returns
        -------
        NiSpace or pandas.DataFrame
            ``self`` if ``store=True`` (default), else the observed statistic per
            parcel as a one-row DataFrame.

        See Also
        --------
        get_within_region_comparisons : p-values and corrected p-values.
        correlate_within_region : per-parcel correlation across subjects.

        References
        ----------
        :cite:`freedman1983`, :cite:`anderson1999`, :cite:`winkler2014`,
        :cite:`westfall1993`.
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:
            lgr.info("*** NiSpace.compare_within_region() - per-parcel group comparison. ***")
            self._check_fit()
            if self._binary_y:
                lgr.critical_raise("binary_y=True: a per-parcel group comparison is not "
                                   "defined for binary Y maps.", ValueError)
            if p_tails not in ("two", "upper", "lower"):
                lgr.critical_raise(f"'p_tails' must be 'two', 'upper' or 'lower', not "
                                   f"'{p_tails}'.", ValueError)
            groups_dependent = _resolve_renamed(
                lgr, "groups_paired", groups_paired, "groups_dependent", groups_dependent,
                removed_in="0.2.0")  # deprecated alias (#89)
            groups_kwargs = {k: v for k, v in (("strategy", groups_strategy),
                                               ("dependent", groups_dependent)) if v is not None}

            Y_transform = self._get_last(Y_transform=Y_transform)
            if not Y_transform:
                lgr.critical_raise("No Y transform: run transform_y() with a two-group or "
                                   "two-session comparison first (e.g. 'hedges(a,b)').",
                                   ValueError)
            Y_transform = _lower_strip_ws(Y_transform)
            self._check_transform(Y_transform)
            design = self._get_transform_design(Y_transform)
            transform_ab = Y_transform
            if design["groups_levels"] is not None:
                transform_ab = _resolve_group_labels(Y_transform, design["groups_levels"])
            _, wildcard, _, args, _ = _parse_transform_formula(transform_ab)
            if design["groups_no_nan"] is None or sorted(args) != ["a", "b"]:
                lgr.critical_raise(
                    f"compare_within_region() needs a comparison of two groups or sessions "
                    f"(e.g. 'hedges(a,b)', 'pairedcohen(post,pre)'), not '{Y_transform}'. "
                    "One-sample tests are not supported yet.", ValueError)
            if isinstance(self._zscore, str) and "y" in self._zscore:
                lgr.warning("Y was z-scored per map (standardize contains 'y'): every subject's "
                            "map was rescaled across its own parcels before the group "
                            "comparison, so each parcel is compared relative to the subject's "
                            "whole map (a global difference disappears, parcels can change "
                            "sign). Use NiSpace(standardize=...) without 'y' to compare "
                            "absolute values.")

            # null maps (shared with permute(what="groups"))
            if n_perm is None:
                cached = self._nulls.get("groups_null")
                info = self._nulls.get("groups_null_info") or {}
                n_perm = 10000
                if cached is not None and info.get("transform") == Y_transform:
                    n_perm = cached.n_perm
            group_nulls = self._get_group_nulls(
                Y_transform, n_perm=n_perm, seed=seed, n_proc=n_proc, groups_kwargs=groups_kwargs,
                memmap_path=memmap_path, require_valid_covariates=True, verbose=verbose,
                desc="Null transformations",
            )
            seed_used = self._nulls["groups_null_info"]["seed"]

            # observed statistic; one map per subject -> mean across subjects
            with _quiet():
                Y_trans_obs = self.get_y(Y_transform=Y_transform)
            stat_name = _CBAR_LABELS_Y.get(wildcard.split("(")[0], wildcard.split("(")[0])
            obs = np.asarray(Y_trans_obs, dtype=float)
            null = np.asarray(group_nulls.data, dtype=float)       # (n_rows, n_perm, n_parcels)
            if obs.shape[0] > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    obs = np.nanmean(obs, axis=0)
                    null = np.nanmean(null, axis=0)
                stat_name = f"Mean {stat_name[0].lower() + stat_name[1:]} across {Y_trans_obs.shape[0]} maps"
            else:
                obs, null = obs[0], null[0]
            levels = design["groups_levels"]
            lgr.info(f"Statistic: {stat_name} ('{Y_transform}'"
                     f"{f'; {_describe_transform(transform_ab, levels)}' if levels is not None else ''}), "
                     f"{null.shape[0]} permutations, p-values {p_tails}-tailed.")

            # raw p per parcel: augmented convention, NaN-safe
            p = _augmented_column_p(obs, null, p_tails)[0]
            p = np.where(np.isnan(obs), np.nan, p)
            k_floor = 2 if p_tails == "two" else 1
            _report_p_floor(Y_transform, (p <= k_floor / (null.shape[0] + 1))[np.newaxis, :],
                            k_floor, null.shape[0])

            stat_df = pd.DataFrame([obs], index=[Y_transform], columns=self._Y.columns,
                                   dtype=self._dtype)
            if store:
                if not hasattr(self, "_cmp_within"):        # objects pickled before this method
                    self._cmp_within, self._p_cmp_within = {}, {}
                key = _get_df_string("compwithin", ytrans=Y_transform)
                self._cmp_within[key] = stat_df
                self._p_cmp_within[key] = pd.DataFrame([p], index=[Y_transform],
                                                       columns=self._Y.columns, dtype=self._dtype)
                self._nulls.setdefault("cmp_within", {})[key] = {
                    "null_dist": null.astype(self._dtype),
                    "n_perm": null.shape[0],
                    "seed": seed_used,
                    "p_tails": p_tails,
                    "stat_name": stat_name,
                }
                self._set_last(cwc_transform=Y_transform)
                return self
            return stat_df

    def get_within_region_comparisons(self, Y_transform=None, mc_method="step_minP",
                                      verbose=None):
        """
        Retrieve per-parcel group comparison results from :meth:`compare_within_region`,
        optionally corrected for multiple comparisons across parcels.

        Parameters
        ----------
        Y_transform : str, optional
            Defaults to the transform of the last :meth:`compare_within_region` call.
        mc_method : str or None, default "step_minP"
            Correction across parcels. Family-wise (all use the same permutations as the raw
            p-values, so the correlation between parcels is accounted for
            :cite:`westfall1993`):

            * ``"step_minP"`` (default), ``"minP"`` -- compare each parcel's p-value with the
              distribution of the smallest p-value across parcels. Valid and balanced for any
              statistic, also when its null spread differs between parcels (e.g. mean
              differences in raw units).
            * ``"step_maxT"``, ``"maxT"`` -- compare each statistic with the distribution of
              the largest statistic across parcels. Assumes comparable null spread across
              parcels (standardized statistics such as Hedges' g); otherwise high-variance
              parcels dominate.

            False discovery rate / p-value based: ``"fdr_bh"``, ``"bonferroni"``,
            ``"holm"``. ``"meff"`` is not supported: it needs a parcel-by-parcel correlation
            matrix estimated from the subjects, which is unreliable with fewer subjects than
            parcels. ``None``: uncorrected p-values only (``"p_corr"`` is None).
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        dict
            ``{"stat_type": str, "mc_method": mc_method, "stat": DataFrame, "p": DataFrame,
            "p_corr": DataFrame or None}``, each DataFrame with one row and one column per
            parcel. ``"stat_type"`` names the tested statistic.
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:
            if Y_transform is None:
                Y_transform = self._last_settings.get("cwc_transform")
            if Y_transform is None:
                lgr.critical_raise("No compare_within_region() results. Run "
                                   "NiSpace.compare_within_region() first.", KeyError)
            Y_transform = _lower_strip_ws(Y_transform)
            key = _get_df_string("compwithin", ytrans=Y_transform)
            cmp_within = getattr(self, "_cmp_within", {})
            if key not in cmp_within:
                available = "\n".join(k.replace("_compwithin", "").replace("ytrans-", "")
                                      for k in cmp_within)
                lgr.critical_raise(f"No compare_within_region() result for Y_transform="
                                   f"'{Y_transform}'. Available:\n{available}", KeyError)
            stat_df = cmp_within[key]
            p_df = self._p_cmp_within[key]
            null_entry = self._nulls.get("cmp_within", {}).get(key)
            stat_type = null_entry["stat_name"] if null_entry else Y_transform

            p_corr_df = None
            if mc_method is not None:
                p_raw = np.asarray(p_df.values, dtype=float)
                if mc_method in ("maxT", "step_maxT", "minP", "step_minP"):
                    if null_entry is None:
                        lgr.critical_raise(f"No null distribution stored for '{Y_transform}' "
                                           "(saved without nulls?): family-wise corrections need "
                                           "it. Re-run compare_within_region().", KeyError)
                    fn = {"maxT": maxT_correction, "step_maxT": step_maxT_correction,
                          "minP": minP_correction, "step_minP": step_minP_correction}[mc_method]
                    null_dist = null_entry["null_dist"]
                    p_corr, _ = fn(
                        np.asarray(stat_df.values, dtype=float),
                        [{"stat": null_dist[b][np.newaxis, :]} for b in range(null_dist.shape[0])],
                        stat="stat", tail=null_entry["p_tails"], how="r", p_raw=p_raw,
                    )
                    p_corr = np.asarray(p_corr, dtype=float)
                elif mc_method == "meff":
                    lgr.critical_raise(
                        "'meff' correction is not supported for compare_within_region(): it "
                        "needs a parcel-by-parcel correlation matrix estimated from the "
                        "subjects, which is unreliable (anti-conservative) with fewer subjects "
                        "than parcels. Use 'step_minP' or 'step_maxT'.", ValueError)
                else:
                    # statsmodels NaNs out every output if one input is NaN: mask, reinsert
                    p_vals = p_raw[0]
                    nan_mask = np.isnan(p_vals)
                    p_corr = np.full(p_raw.shape, np.nan)
                    if not nan_mask.all():
                        p_corr_valid, _ = mc_correction(p_vals[~nan_mask], alpha=0.05,
                                                        method=mc_method, dtype=self._dtype)
                        p_corr[0, ~nan_mask] = p_corr_valid
                p_corr_df = pd.DataFrame(p_corr, index=p_df.index, columns=p_df.columns,
                                         dtype=self._dtype)

            lgr.info(f"Returning compare_within_region results: \n"
                     f"{print_arg_pairs(Y_transform=Y_transform, mc_method=mc_method)}")
            return {"stat_type": stat_type, "mc_method": mc_method, "stat": stat_df, "p": p_df,
                    "p_corr": p_corr_df}

    # PERMUTE ======================================================================================

    def permute(self, what, method=None, X_reduction=None, Y_transform=None, xsea=None,
                n_perm=None,
                maps_which="X", maps_nulls=None, maps_method=None, maps_options=None,
                maps_batch_size=None,
                memmap_path=None,
                dist_mat=None,
                groups_strategy=None, groups_dependent=None,
                sets_X_background=None,
                p_tails=None, pooled_p="auto",
                n_proc=None, seed=None, store=True, verbose=None, force_dict=False,
                **kwargs):
        """
        Estimate exact non-parametric p-values via permutation testing, or parametric
        p-values with PaSTA (``maps_method="pasta"``).

        Parameters
        ----------
        what : str or list of str
            What to permute. One or more of:
            ``"maps"`` — spatially constrained null maps for X and/or Y brain maps;
            ``"groups"`` — Y group labels (requires ``Y_transform``); :cite:`dukart2021`.
            The transform is recomputed after shuffling labels (independent groups) or
            swapping sessions within subjects (dependent groups). If between-subject covariates were regressed
            out with :meth:`clean_y`, the Freedman-Lane procedure is used instead
            :cite:`freedman1983,winkler2014`: residuals of the covariates-only model are
            permuted and the covariate regression is repeated for every permutation, so
            covariates associated with group are accounted for. The null maps are cached and
            shared with :meth:`compare_within_region`.
            ``"sets"`` — X set membership labels (requires XSEA);
            ``"pairs"`` — within-pair colocalization against a between-pair null
            (SPICE test; requires N matched maps in both X and Y). :cite:`weinstein2021` Pairs can
            be subjects, studies, tracer targets, or any unit for which one map
            exists in each modality.
            Allowed combinations for multi-element lists: ``["maps", "groups"]``,
            ``["maps", "sets"]``, ``["groups", "sets"]``. Three-way simultaneous
            permutation is not supported and falls back to ``["groups", "sets"]``.
            ``"pairs"`` cannot be combined with other modes.
        method : str, optional
            Colocalization method. Defaults to the method used in the last
            :meth:`colocalize` call.
        X_reduction : str, optional
            X dimensionality-reduction label. Defaults to last used.
        Y_transform : str, optional
            Y transformation label. Defaults to last used.
        xsea : bool, optional
            Whether to run in XSEA mode. Defaults to last used.
        n_perm : int, None, or "auto", optional
            Number of permutations. ``None``/``"auto"`` (default): inherited from
            ``maps_nulls`` if provided (number of null maps per label), otherwise
            10000. An explicit value smaller than the number of provided null
            maps uses the first ``n_perm`` of them.
        maps_which : str or list of str, optional
            Which data to generate null maps for: ``"X"``, ``"Y"``, or
            ``["X", "Y"]``. Default is ``"X"``.
        maps_nulls : dict, optional
            Pre-computed null maps as ``{map_name: array(n_perm, n_parcels)}``.
            Bypasses null map generation entirely. Raises ``ValueError`` if keys
            do not cover the permuted maps' labels (one map + one key are matched
            automatically) or if arrays have fewer than an explicit ``n_perm``.
        maps_method : str, optional
            Null map generation method. Auto-selected from the parcellation when
            not set: ``"cornblath"`` (spin test) for cortical parcellations with a surface
            space, ``("cornblath", "moran")`` for cortex + subcortex parcellations with a
            cortical surface, ``"moran"`` otherwise (volume-only or subcortical parcellations,
            or no parcellation). ``bench1-1`` shows the false-positive rates. Options:
            ``"moran"`` / ``"msr"``, ``"variomoran"`` / ``"variomsr"``,
            ``"cornblath"`` / ``"spin"`` (surface only), ``"alexander_bloch"``,
            ``"burt2018"``, ``"burt2020"``, ``"random"``. Results are stored per
            null method, so calls with different methods coexist; getters
            (:meth:`get_p_values`, :meth:`plot`, ...) take ``maps_method`` to
            choose and default to the last-used method.

            ``"pasta"``: no null maps; a parametric test, PaSTA :cite:`liu2027pasta`
            (``brain-pasta`` package, PolyForm Noncommercial License 1.0.0). Per map, a
            stable variogram is fit (Gaussian maps, stationary and isotropic spatial
            autocorrelation, Euclidean distances between parcel centroids); the fitted
            covariances give Dutilleul's effective sample size N_eff
            :cite:`dutilleul1993`, and the correlation is tested with N_eff - 2 degrees
            of freedom. Only for ``what="maps"`` with ``"pearson"`` or ``"spearman"``
            colocalizations (no Z regression, multivariate methods, XSEA, or
            ``binary_y``); one p-value per Y × X pair. ``n_perm``, ``maps_which``,
            ``pooled_p`` and ``memmap_path`` have no effect; results are stored under
            the requested ``maps_which``. Null-distribution-based corrections
            (``maxT``, ``minP``, ...) are not available. To test the mean
            colocalization across several Y maps (the counterpart of
            ``pooled_p="mean"``), test the mean of the z-scored Y maps instead:
            ``NiSpace(..., standardize="xyz")``, :meth:`transform_y` with
            ``"mean(y)"``, then ``colocalize("pearson")`` and this method. For Pearson,
            the mean correlation across Y maps is proportional to the correlation
            with this mean map, so both test the same null hypothesis; the stored
            colocalization is the correlation with the mean map.

            Hemispheres: an isotropic variogram cannot model the correlation between
            homotopic regions, so a whole-brain test of bilateral data is too liberal.
            With parcels in both hemispheres (from
            :meth:`~nispace.core.parcellation.Parcellation.get_parcel_hemi`: the
            ``hemi-L``/``hemi-R`` label prefixes, else the side of the parcellation image
            that holds most of a parcel; without a parcellation from the label prefixes;
            or ``maps_options["hemi"]``), PaSTA therefore runs within each hemisphere and
            the two Fisher-z correlations are combined, weighted by N_eff - 3, assuming
            correlation ``maps_options["k"]`` between the hemispheres' test statistics. The
            default ``k=1`` is valid for any dependence between the hemispheres
            and conservative when maps are only partly symmetric (the test then has
            about the effective sample size of one hemisphere). Parcels set to None in
            ``hemi`` (or, without a parcellation, labels without a prefix) are left
            out of the test. Data from one hemisphere are tested in one run. For ``"spearman"``, maps are ranked
            within each hemisphere.

            This is the p-value of this method, with its limitations: in bilateral
            mode, it tests the combined *within-hemisphere* correlation, not the stored
            whole-brain correlation. The two agree closely for typical maps, but the
            within-hemisphere correlation ignores mean differences between the
            hemispheres, so they can differ for strongly lateralized maps. Pairs with
            too small N_eff (<= 3 in a hemisphere) or failed variogram fits get
            p = NaN, with a warning. With subcortex, rough maps can give too many false
            positives (in simulations about 0.10-0.13 at alpha = 0.05), since cortex and
            subcortex share one variogram; check results with a cortex-only
            parcellation.
        maps_options : dict, optional
            Options of the null-map method in ``maps_method``, e.g.
            ``maps_options={"n_components": 30, "procedure": "all"}``. An option that the
            method in use does not take raises ``TypeError``; with a cortex/subcortex pair
            (e.g. ``("cornblath", "moran")``), each option goes to the method that takes it.
            Changed options regenerate cached null maps. Options of all methods:

            - ``use_existing`` (bool, default True): reuse null maps cached by an earlier
              call when data, method and options match.
            - ``spin_mat``: pre-computed spin matrix (spin methods).
            - ``centroids`` (bool, default False), ``parc_resample`` (int, mm, default 2),
              ``lr_mirror_dist_mat`` (bool, default False): how the distance matrix is
              computed from the parcellation, if it has to be computed.
            - ``split_hemi`` (bool or None): generate null maps separately per hemisphere.

            Method-specific options: ``"moran"``/``"variomoran"``: ``n_components``,
            ``procedure`` (``"singleton"`` or ``"all"``), ``joint``, ``spectrum``, ``tol``,
            ``fit_variogram``, ``variogram_*``; ``"burt2018"``/``"burt2020"``: the
            brainsmash options; spin methods and ``"random"``: none. Details:
            :func:`~nispace.nulls.generate_null_maps`.

            ``maps_method="pasta"``: ``k`` (float in [0, 1], default 1: assumed
            correlation between the two hemispheres' test statistics, see above);
            ``hemi`` (``"L"``/``"R"``/None per parcel as array-like or Series matched to
            the parcel labels, or ``"L"``/``"R"`` for single-hemisphere data; None
            excludes a parcel; default: the parcellation's assignment, else the label
            prefixes); ``coords`` (array of shape (n_parcels, 3); default: the
            parcellation's centroids, required without a parcellation);
            ``use_dist_mat`` (bool, default False: use the parcellation's distance
            matrix, or ``dist_mat``, instead of Euclidean distances between centroids);
            further ``pasta.pasta`` options (e.g. ``qd``, ``nugget``, ``max_nfev``).

            Replaces the ``maps_*`` and ``distmat_*`` keyword arguments of NiSpace
            0.1.0b3 and earlier (e.g. ``maps_n_components=30``); these still work, with a
            warning, until NiSpace 0.2.0.
        maps_batch_size : int, False, or None, optional
            Bounds peak memory for large ``maps_which`` sides (e.g. a
            full-transcriptome X with thousands of gene rows) by generating and
            reducing null maps in map-batches instead of materializing the full
            ``(n_maps, n_perm, n_parcels)`` null-map cube at once. Only applies
            when the permuted side is consumed row-independently by ``method``
            -- always true for the Y side, and true for the X side only for
            univariate methods (``pearson``/``spearman``/``mi``/``slr``). Multivariate X (``mlr``/
            ``dominance``/``pls``/``pcr``/``lasso``/``ridge``/``elasticnet``)
            cannot be map-batched (all X rows are fit jointly per permutation)
            and always uses the normal path regardless of this setting.
            ``None`` (default) -- adaptive, sized from a target per-batch
            memory ceiling; a no-op when the permuted side already fits under
            it (e.g. the common case of a handful of maps).
            ``int`` -- explicit map-batch size.
            ``False`` -- disable batching entirely (always use the normal
            path); needed if you require :meth:`local_colocalization`'s
            ``null=True`` afterward, since the batched path does not cache a
            full null-map cube (a warning is logged when this matters).
        memmap_path : str, Path, or True, optional
            Keep the null maps on disk (``.npy`` memmap) instead of in RAM: a file
            path, or ``True`` for a new temporary file. Group-permutation nulls are
            written to disk as they are generated; spatial null maps are generated in
            memory and then moved to disk (map-batched generation, see
            ``maps_batch_size``, does not use it: it already bounds memory). If one
            run creates several null sets from one path, ``_X``/``_Y`` (X and Y map
            nulls) or ``_groups`` (group nulls next to map nulls) is appended to the
            file name. Default None (in RAM).
        dist_mat : array-like of shape (n_parcels, n_parcels), optional
            Pre-computed geodesic distance matrix. Generated from the
            parcellation if not provided (and required by the null method).
        groups_strategy : str, optional
            ``what="groups"`` only: ``"shuffle"`` (default), ``"proportional"``, or
            ``"draw"``.
        groups_dependent : bool or "auto", optional
            ``what="groups"`` only: dependent groups (e.g. sessions of the same subjects):
            labels are swapped within subjects (requires the ``subjects`` passed to
            :meth:`transform_y`). ``"auto"`` (default) infers it from the Y transform (e.g.
            ``pairedcohen``, ``elemdiff``). Renamed from ``groups_paired`` in 0.1.0 (the
            old name still works, with a warning, until 0.2.0).
        sets_X_background : array-like of shape (n_maps, n_parcels), optional
            Background X map pool for set permutation. If not provided, the
            unique observed X maps are used as the background. Random sets are
            drawn uniformly from this pool and reuse each observed set's
            weights. If the pool holds several maps per entity (e.g., several
            tracers per PET target, as in ``"All-Sets"``), entities with many
            maps are drawn more often than in target-balanced observed sets.
            The null stays valid, but its reference is "random maps", not
            "random targets".
        p_tails : str or dict, optional
            P-value tail(s). ``"two"``, ``"upper"``, or ``"lower"``. Can be a
            dict keyed by statistic name (e.g. ``{"rho": "two"}``); methods with
            several statistics (e.g. ``"mlr"``) need the dict with one entry per
            statistic. Defaults to method-appropriate tails.
        pooled_p : str or bool, optional
            How to aggregate across Y maps before computing p-values:
            ``"mean"`` or ``"median"`` (average first, one p-value per X map),
            ``False`` (one p-value per Y×X pair),
            ``"auto"`` (default) — ``False`` for single-Y, ``"mean"`` otherwise.
            For ``what="groups"``, ``pooled_p`` is not a free choice — it always
            answers a group-level question and is forced to ``"mean"``
            regardless of what is passed (with a warning if the requested value
            conflicts), including when ``"auto"`` would otherwise resolve to
            ``False``.
            For ``what="pairs"``, within-pair coupling is always aggregated
            across pairs; ``"mean"`` and ``"median"`` are both valid and control
            the aggregation function; ``False`` falls back to ``"mean"``.
            For a correlation-based ``method`` (``"pearson"``/``"spearman"``), this pooling always
            averages/medians the ``"rho"`` values on the Fisher-z scale --
            never raw, bounded correlation coefficients -- regardless of
            whether :meth:`colocalize`'s own ``r_to_z`` was ``True`` (the
            default; already Fisher-z, pooled as-is) or ``False`` (raw rho is
            transformed on the fly for this pooling step only; the stored,
            unpooled ``"rho"`` itself is unaffected and stays raw). This is
            not a free choice -- averaging raw correlation coefficients is
            never statistically valid, so there is no way to opt out of it.
        n_proc : int, optional
            Number of parallel processes. Defaults to the value set at init.
        seed : int, optional
            Random seed for reproducibility. Defaults to the seed set at init
            (``NiSpace(seed=...)``) if not given here.
        store : bool, optional
            Store p-values and z-scores in the object. Default is True.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.
        force_dict : bool, optional
            Always return a dict even when the result has a single statistic.
        **kwargs
            Deprecated, removed in NiSpace 0.2.0: ``maps_*``/``distmat_*`` options (use
            ``maps_options``) and colocalization options (run :meth:`colocalize` with
            them first). Colocalization options are only used if :meth:`colocalize` has
            not been run for ``method`` yet; otherwise they must match the stored ones.
            Unknown keys raise ``TypeError``.

        Returns
        -------
        NiSpace, DataFrame, dict of DataFrames, or tuple
            ``self`` if ``store=True`` (default). Otherwise the p-values, indexed by
            Y labels × X labels, together with the null distribution. A dict is returned when
            the colocalization method produces multiple statistics or when
            ``force_dict=True``.

        """
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)
        _seed_requested = seed  # cached group nulls are reused for any seed unless one is given
        seed = seed if seed is not None else self._seed

        ## check if fit was run
        self._check_fit()

        ## options: maps_options dict; deprecated flat maps_*/distmat_* keys (until 0.2.0)
        maps_options = _flat_maps_options(maps_options, kwargs)
        if "groups_paired" in kwargs:  # deprecated alias (#89)
            groups_dependent = _resolve_renamed(
                lgr, "groups_paired", kwargs.pop("groups_paired"), "groups_dependent",
                groups_dependent, removed_in="0.2.0")

        ## check for allowed permutation combinations
        # check what variable (validated first: the "maps" membership check right
        # below assumes 'what' is already a list, and would raise a confusing
        # TypeError instead of this ValueError for e.g. an int/float 'what')
        if isinstance(what, str):
            what = [what]
        elif isinstance(what, (list, tuple)):
            what = list(what)
        else:
            lgr.critical_raise(f"'what' must be list, tuple, or string, not {type(what)}",
                               ValueError)

        ## PaSTA: parametric test instead of null maps (see _permute_pasta)
        _is_pasta = False
        if maps_method is not None:
            _pasta_label = _maps_null_label(maps_method)
            if "pasta" in _pasta_label.split("+"):
                if _pasta_label != "pasta":
                    lgr.critical_raise(
                        f"maps_method={maps_method!r}: PaSTA is a parametric test and cannot be "
                        "combined with null maps in a cortex/subcortex pair. Use "
                        "maps_method='pasta' alone.", ValueError)
                if what != ["maps"]:
                    lgr.critical_raise(
                        f"maps_method='pasta' only works with what='maps' (got {what}). PaSTA "
                        "replaces null maps and cannot be combined with group, set or pair "
                        "permutation.", ValueError)
                _is_pasta = True
        if _is_pasta:
            lgr.info("*** NiSpace.permute() - Estimate parametric p values (PaSTA). ***")
        else:
            lgr.info("*** NiSpace.permute() - Estimate exact non-parametric p values. ***")

        ## map permutation: raise early only when parc is genuinely needed
        if "maps" in what and self._parc is None and not _is_pasta:
            _has_nulls    = maps_nulls is not None or (self._nulls.get("maps_null") is not None)
            _has_dist     = dist_mat is not None
            _is_spin      = maps_method in _SPIN_METHODS if maps_method else False
            _is_dist_free = maps_method in _DISTMAT_FREE_METHODS if maps_method else False
            if not (_has_nulls or (_has_dist and not _is_spin) or _is_dist_free):
                lgr.critical_raise(
                    "Map null map generation requires a parcellation. Provide one via "
                    "NiSpace(parcellation=...), or supply pre-computed null maps (maps_nulls=) "
                    "or a distance matrix (dist_mat=) with a non-spin null method.",
                    ValueError,
                )
        what = sorted(what)
        if self._binary_y and "groups" in what:
            lgr.critical_raise(
                "binary_y=True: Group label permutation (permute='groups') cannot be used "
                "with binary Y data. Binary maps are a fixed observed result (e.g., a "
                "meta-analytic cluster); scrambling group labels is not a valid null model. "
                "Use permute='maps' with maps_which='X', or supply NiMARE coordinate-sampling "
                "null maps via maps_nulls= and maps_which='Y'.",
                ValueError,
            )
        # check maps_which variable
        if maps_which:
            if isinstance(maps_which, str):
                maps_which = [m for m in maps_which]
            maps_which = sorted(maps_which)
            if maps_which not in [["X"], ["Y"], ["X", "Y"]]:
                lgr.critical_raise(f"'maps_which' has to be 'X', 'Y', or ['X', 'Y'] not '{maps_which}'",
                                   ValueError)
        # validate/resolve the requested combination of permutation targets against
        # the central registry (raises for anything not defined there)
        try:
            what, perm_info, maps_which, combo_warnings = _resolve_permute_combo(what, maps_which)
        except ValueError as e:
            lgr.critical_raise(str(e), ValueError)
        for w in combo_warnings:
            lgr.warning(w)
        lgr.info(f"Permutation of: {perm_info}.")

        ## resolve n_perm: None/"auto" -> inherit from provided null maps, else 10000
        _n_perm_arg = n_perm
        if n_perm is None or (isinstance(n_perm, str) and n_perm == "auto"):
            if "maps" in what and maps_nulls is not None:
                n_perm = _null_maps_n_perm(maps_nulls)
                lgr.info(f"Using n_perm={n_perm} from the provided null maps.")
            else:
                n_perm = 10000
            
        ## settings
        _rank_kwarg = kwargs.pop("rank", None)
        method, X_reduction, Y_transform, xsea, rank, zy_matched, regress_z = self._get_last(
            method=method,
            X_reduction=X_reduction,
            Y_transform=Y_transform,
            xsea=xsea,
            rank=None,
            zy_matched=None,
            regress_z=None,
        )
        if _rank_kwarg is not None:
            rank = _rank_kwarg
        if "spearman" in method:
            rank = True
        if _is_pasta:
            if method not in ("pearson", "spearman"):
                lgr.critical_raise(
                    f"maps_method='pasta' supports the 'pearson' and 'spearman' colocalization "
                    f"methods, not '{method}'. PaSTA tests a bivariate correlation; "
                    "multivariate methods need null maps.", ValueError)
            if xsea:
                lgr.critical_raise(
                    "maps_method='pasta' does not support XSEA: set-level statistics need null "
                    "maps.", ValueError)
            if self._binary_y:
                lgr.critical_raise(
                    "maps_method='pasta' does not support binary_y=True: PaSTA's variogram model "
                    "assumes continuous, Gaussian maps.", ValueError)
            if maps_nulls is not None:
                lgr.critical_raise(
                    "maps_method='pasta' does not use null maps; do not pass maps_nulls.",
                    ValueError)
            # maps_options belong to PaSTA (k, hemi, coords, use_dist_mat, brain-pasta options)
            pasta_kwargs = dict(maps_options)
            _check_kwargs(lgr, pasta_kwargs, {"k", "hemi", "coords", "use_dist_mat"} | _pasta_options(),
                          "permute(maps_method='pasta', maps_options=...)")

        # distance matrix generation (centroids/parc_resample only when given: the stored or
        # parcellation's distance matrix is used unless they ask for a different one)
        dist_mat_kwargs = {"dist_mat_type": "null_maps"} | {
            k: maps_options[k] for k in ("centroids", "parc_resample")
            if k in maps_options and not _is_pasta}
        # null maps generation
        maps_kwargs = {
            "nispace_nulls": self._nulls,
            "use_existing": True,
            "null_maps": maps_nulls,
            "null_method": maps_method,
            "spin_mat": None,
            "lr_mirror_dist_mat": False,
            "parc_resample": 2,
            "parc_name": self._parc._name if self._parc else None,
        }
        _maps_user = {} if _is_pasta else dict(maps_options)
        maps_kwargs |= _maps_user
        if _maps_user and maps_nulls is not None:
            lgr.critical_raise(
                f"maps_options {sorted(_maps_user)} would have no effect: maps_nulls are "
                "given, so no null maps are generated.", TypeError)
        _dm_options = sorted(k for k in ("centroids", "parc_resample") if k in _maps_user)
        if _dm_options and dist_mat is not None:
            lgr.critical_raise(
                f"maps_options {_dm_options} would have no effect: they choose how the "
                "distance matrix is computed, and dist_mat is given.", TypeError)
        if "maps" not in what and maps_options:
            lgr.critical_raise(
                f"permute(what={what}) does not use spatial null maps; maps_options "
                f"{sorted(maps_options)} only apply when what includes 'maps'.", TypeError)
        # resolve null_method and null_space from parcellation -- only for map nulls; for
        # groups/sets/pairs this would log a misleading default and load/fit the null space
        if "maps" in what and not _is_pasta:
            if self._parc is not None:
                null_space_result = self._parc.get_null_space()
                _is_split_strategy = isinstance(null_space_result[0], tuple)
                if _is_split_strategy:
                    (cx_null_space, _), (sc_null_space, _) = null_space_result
                    # null_space = MNI sc space for image loading; cx surface handled in _get_null_maps
                    null_space = sc_null_space
                else:
                    null_space = null_space_result[0]
                if maps_kwargs["null_method"] is None:
                    if _is_split_strategy:
                        _, cx_m = null_space_result[0]
                        _, sc_m = null_space_result[1]
                        maps_kwargs["null_method"] = (cx_m, sc_m)
                        lgr.info(f"Using default split null method (cx='{cx_m}', sc='{sc_m}') "
                                 f"(cx space: '{cx_null_space}', sc space: '{sc_null_space}').")
                    else:
                        maps_kwargs["null_method"] = null_space_result[1]
                        lgr.info(f"Using default null method '{null_space_result[1]}' "
                                 f"(parcellation null space: '{null_space}').")
                # ensure null_space is loaded and fitted so backward-compat properties work in _get_null_maps
                self._parc._ensure_image_loaded(null_space)
                if null_space not in self._parc._hemi_dict:
                    self._parc._fit_space(null_space)
                if self._parc._space is None:
                    self._parc._space = null_space
                # pass precomputed spin matrix for any spin method (generate_null_maps validates shape)
                _cx_m = maps_kwargs["null_method"][0] if isinstance(maps_kwargs["null_method"], tuple) else maps_kwargs["null_method"]
                if _cx_m in _SPIN_METHODS:
                    cached = self._parc_spin_mat or self._parc.get_spin_mat(null_space)
                    if cached is not None:
                        maps_kwargs["spin_mat"] = cached
            else:
                if maps_kwargs["null_method"] is None:
                    maps_kwargs["null_method"] = "moran"
                    lgr.info("No parcellation set; defaulting null method to 'moran'.")
        if "maps" in what and not _is_pasta:
            _cx_m, _sc_m = _parse_null_method(maps_kwargs["null_method"])
            _check_kwargs(lgr, _maps_user,
                          _PERMUTE_MAPS_OPTIONS | _null_method_options(_cx_m)
                          | (_null_method_options(_sc_m) if _sc_m else set()),
                          f"permute(maps_method={maps_kwargs['null_method']!r}, maps_options=...)",
                          signature={"maps_which", "maps_nulls", "maps_method",
                                     "maps_batch_size", "memmap_path", "dist_mat"})
        # groups permutation (defaults and validation: _get_group_nulls())
        groups_kwargs = {k: v for k, v in (("strategy", groups_strategy),
                                           ("dependent", groups_dependent)) if v is not None}
        if groups_kwargs and "groups" not in what:
            lgr.critical_raise(
                f"permute(what={what}) does not permute group labels; "
                f"{sorted('groups_' + k for k in groups_kwargs)} only apply when what "
                "includes 'groups'.", TypeError)
        # remaining keys are colocalization options (see colocalize(); deprecated here); check
        # them now, before any null maps are generated
        _check_kwargs(lgr, kwargs, _coloc_options(method), f"permute(method='{method}')",
                      signature=_signature_names(NiSpace.permute))
        _coloc_given = sorted(kwargs) + (["rank"] if _rank_kwarg is not None else [])
        if _coloc_given:
            lgr.warning(f"Colocalization options in permute() ({', '.join(_coloc_given)}) are "
                        "deprecated since NiSpace 0.1.0 and will be removed in NiSpace 0.2.0: "
                        "pass them to colocalize() and run it before permute().")
        # memmap: map nulls get _X/_Y per side below; group nulls next to map nulls get _groups
        maps_kwargs["memmap_path"] = memmap_path
        groups_memmap_path = memmap_path
        if "maps" in what and memmap_path is not None and memmap_path is not True:
            groups_memmap_path = Path(memmap_path).with_name(
                f"{Path(memmap_path).stem}_groups{Path(memmap_path).suffix}")
        # colocalization
        coloc_kwargs = {
            "xsea": xsea,
            "n_proc": n_proc,
            "seed": seed,
        } | kwargs
        
        ## merge with settings from current NiSpace object        
        n_proc = n_proc if n_proc is not None else self._n_proc
        dtype = self._dtype
        
        ## check if colocalize was run
        xsea = True if ("sets" in what) or (xsea == True) else False
        if not self._check_colocalize(method, None, X_reduction, Y_transform, xsea,
                                      raise_error=False):
            lgr.warning(f"'{method}' colocalization was not run before. Running now.")
            self.colocalize(method, X_reduction, Y_transform, **coloc_kwargs,
                            **({"rank": _rank_kwarg} if _rank_kwarg is not None else {}))
            # colocalize() resolves rank/regress_z/zy_matched through its own conditional
            # logic (Z regression, zy_matched, clean_y interactions, etc.).  Refresh
            # local variables so the null-map pre-ranking/regression block below uses
            # exactly the same settings as the observed colocalization just computed.
            rank       = self._last_settings["rank"]
            regress_z  = self._last_settings["regress_z"] or ""
            zy_matched = self._last_settings["zy_matched"]
            if "spearman" in method:
                rank = True
        elif kwargs:
            # colocalize() already ran: permute() tests its stored result, so colocalization
            # options given here would have no effect unless they match the stored ones
            _stored = self._coloc_kwargs_by_method.get(method, {})
            _differ = sorted(k for k, v in kwargs.items()
                             if k not in _stored or repr(_stored[k]) != repr(v))
            _group_keys = [k for k in _differ if k in ("groups", "subjects")]
            if _group_keys:
                lgr.critical_raise(
                    f"permute() got {_group_keys}, which are only used when permute() has to "
                    "run transform_y() itself. The colocalization was already run, so the "
                    "group labels given to transform_y() are used. Remove "
                    f"{_group_keys} here; to change the groups, re-run transform_y() and "
                    "colocalize().", ValueError)
            if _differ:
                lgr.critical_raise(
                    f"'{method}' colocalization was already run; permute() tests that result, "
                    f"so the colocalization option(s) {_differ} would have no effect here. Pass "
                    "them to colocalize() (re-run it), then call permute() without them.",
                    ValueError)

        ## get observed data
        # X
        if not X_reduction:
            _X_obs = self._X
        else:
            lgr.info(f"Loading dimensionality-reduced X data, reduction method = '{X_reduction}'.")
            with _quiet():
                _X_obs = self.get_x(X_reduction=X_reduction)
        _X_obs_arr = np.array(_X_obs, dtype=dtype)
        if xsea:
            if getattr(self, "_xsea", False):
                _X_obs_arr = {set_name: np.array(set_X, dtype=dtype) 
                              for set_name, set_X in _X_obs.groupby(level="set", sort=False)}
            else:
                lgr.critical_raise("permute(what='sets') / xsea=True needs XSEA colocalizations: "
                                   "run colocalize(..., xsea=True) first.", ValueError)
        # Y
        _Y_obs = self._Y
        _Y_obs_arr = np.array(_Y_obs, dtype=dtype)
        if Y_transform:
            lgr.info(f"Loading transformed Y data, transform = '{Y_transform}'.")
            with _quiet():
                _Y_trans_obs = self.get_y(Y_transform=Y_transform)
            _Y_trans_obs_arr = np.array(_Y_trans_obs, dtype=dtype)
        # Z
        _Z_obs = self._Z
        _Z_obs_arr = np.array(_Z_obs, dtype=dtype)


        ## get observed colocalizations as numpy arrays
        lgr.info(f"Loading observed colocalizations (method = '{method}').")
        with _quiet():
            _colocs_obs = self.get_colocalizations(
                method,
                X_reduction=X_reduction,
                Y_transform=Y_transform,
                xsea=xsea,
                force_dict=True,
            )
        _colocs_obs = {stat: np.array(df, dtype=dtype) for stat, df in _colocs_obs.items()}

        # whether the stored "rho" (pearson/spearman) is already Fisher-z (the
        # colocalize() call's own r_to_z, default True) -- needed below wherever "rho" gets
        # pooled (mean/median) across Y maps or pairs: averaging *raw* bounded correlation
        # coefficients is never valid, so pooling always forces the Fisher-z scale for
        # "rho" regardless of r_to_z, applying rho_to_z() on the fly only when the stored
        # value isn't already on that scale (r_to_z=False) -- never a double-transform.
        _rho_already_z = self._coloc_kwargs_by_method.get(method, {}).get("r_to_z", True)

        ## PaSTA — early return, parametric test instead of null maps
        if _is_pasta:
            return self._permute_pasta(
                method=method, X_reduction=X_reduction, Y_transform=Y_transform, rank=rank,
                zy_matched=zy_matched, regress_z=regress_z, X_obs=_X_obs,
                Y_obs=_Y_trans_obs if Y_transform else _Y_obs, maps_which=maps_which,
                pasta_kwargs=pasta_kwargs, dist_mat=dist_mat, dist_mat_kwargs=dist_mat_kwargs,
                p_tails=p_tails, pooled_p=pooled_p,
                n_perm_given=_n_perm_arg not in (None, "auto"),
                memmap_path=memmap_path, seed=seed, n_proc=n_proc, store=store,
                force_dict=force_dict,
            )

        ## pairs permutation (SPICE) — early return, bypasses null-map generation
        if what == ["pairs"]:
            # validation
            if self._X.shape[0] != self._Y.shape[0]:
                lgr.critical_raise(
                    f"what='pairs' requires X and Y to have the same number of maps "
                    f"(got X: {self._X.shape[0]}, Y: {self._Y.shape[0]}). "
                    "Fit NiSpace with matched per-pair X and Y data.",
                    ValueError,
                )
            if self._X.shape[0] < 3:
                lgr.critical_raise(
                    f"what='pairs' requires at least 3 pairs (got {self._X.shape[0]}).",
                    ValueError,
                )
            if Y_transform:
                lgr.critical_raise(
                    "what='pairs' cannot be combined with Y_transform. "
                    "Fit NiSpace with raw per-pair Y maps, or use what='groups' instead.",
                    ValueError,
                )
            if self._X.index.tolist() != self._Y.index.tolist():
                lgr.warning(
                    "X and Y index labels do not match. Pair matching is done positionally "
                    "(same row order assumed for X and Y)."
                )
            # pooled_p resolution
            if pooled_p == "auto" or pooled_p is True:
                pooled_p = "mean"
            elif pooled_p is False:
                lgr.warning(
                    "pooled_p=False is not supported for what='pairs' (within-pair "
                    "coupling is always aggregated across pairs). Falling back to 'mean'."
                )
                pooled_p = "mean"
            elif pooled_p not in ("mean", "median"):
                lgr.critical_raise(f"pooled_p must be 'auto', 'mean', 'median' or False, got "
                                   f"{pooled_p!r}.", ValueError)
            # get the N×N coloc matrix (first stat key)
            _stat = next(iter(_colocs_obs))
            _mat = _colocs_obs[_stat]   # (N, N) float32 array
            # never average raw (bounded, non-additive) correlation coefficients: pool on
            # the Fisher-z scale regardless of r_to_z, converting only if the stored "rho"
            # isn't already on that scale -- see _rho_already_z above
            _pool_as_z = _stat == "rho" and not _rho_already_z
            if _pool_as_z:
                _mat = rho_to_z(_mat)
            _N = _mat.shape[0]
            _agg = np.median if pooled_p == "median" else np.mean
            _observed = float(_agg(np.diag(_mat)))
            lgr.info(
                f"Pairs permutation: N={_N}, observed within-pair {_stat} "
                f"({pooled_p}) = {_observed:.4f}"
                f"{' (Fisher-z scale)' if _pool_as_z else ''}."
            )
            # build null key for cache lookup
            _perm = "pairs"
            _null_key = _get_df_string(
                "null",
                xdimred=X_reduction,
                ytrans=Y_transform,
                method=method,
                xsea=xsea,
                perm=_perm,
                pooled_p=pooled_p,
            )
            # cache check
            _pairs_null_entry = self._nulls.get("pairs_null", {}).get(_null_key)
            if (_pairs_null_entry is not None
                    and _pairs_null_entry.get("n_perm", 0) >= n_perm
                    and _pairs_null_entry.get("null_method") == "pairs"):
                lgr.info("Using cached pairs permutation null distribution.")
                _null_dist = _pairs_null_entry["null_dist"]
            else:
                # vectorized null: shuffle row indices for each permutation
                rng = np.random.default_rng(seed)
                _sigmas = np.argsort(rng.random((_N, n_perm)), axis=0).T   # (n_perm, N)
                _null_dist = _agg(_mat[_sigmas, np.arange(_N)], axis=1).astype(dtype)  # (n_perm,)
            # p-value
            _p_val = float(null_to_p(_observed, _null_dist, tail="upper"))
            lgr.info(f"Pairs permutation p-value ({pooled_p}): {_p_val:.4f}.")
            # build output DataFrame
            _p_df = pd.DataFrame(
                [[_p_val]], index=["within_pair"], columns=["all"], dtype=dtype
            )
            _p_data = {_stat: _p_df}
            # store
            if store:
                self._nulls.setdefault("pairs_null", {})[_null_key] = {
                    "null_dist":   _null_dist,
                    "observed":    _observed,
                    "n_perm":      n_perm,
                    "null_method": "pairs",
                    "stat":        _stat,
                }
                _p_key = _get_df_string(
                    "p",
                    xdimred=X_reduction,
                    ytrans=Y_transform,
                    method=method,
                    stat=_stat,
                    xsea=xsea,
                    perm=_perm,
                    pooled_p=pooled_p,
                )
                self._p_colocs[_p_key] = _p_df
                self._set_last(
                    method=method,
                    X_reduction=X_reduction,
                    Y_transform=Y_transform,
                    xsea=xsea,
                    rank=rank,
                    zy_matched=zy_matched,
                    regress_z=regress_z,
                    perm=_perm,
                    pooled_p=pooled_p,
                )
                return self
            else:
                if force_dict or len(_p_data) > 1:
                    return _p_data, _null_dist
                return _p_df, _null_dist

        ## resolve pooled_p: "auto" -> decide based on the number of rows that are actually
        # being colocalized (i.e. the Y_transform output, not the raw per-subject Y -- for a
        # group comparison this is usually a single group-difference map even though the raw
        # Y has one row per subject), "median"/"mean" -> calculate p based on mean/median
        # colocalization across Y rows, False -> calculate p for every Y row individually,
        # anything else -> defaults to mean
        _n_y_rows = next(iter(_colocs_obs.values())).shape[0]

        # what="groups" always answers a group-level question, so pooled_p isn't a
        # free choice for it -- it's forced by the mode. Returns pooled_p unchanged
        # (still possibly "auto") for any other what (maps/sets/pairs), where
        # pooled_p remains a free, meaningful choice resolved by the generic
        # auto-resolution block below.
        pooled_p, mode_warning = _resolve_permute_mode_settings(what, pooled_p)
        if mode_warning:
            lgr.warning(mode_warning)

        if pooled_p:
            if pooled_p == "auto":
                if _n_y_rows == 1 or self._x_with_self:
                    pooled_p = False
                elif _n_y_rows > 1:
                    pooled_p = "mean"
            elif pooled_p is True:
                pooled_p = "mean"
            elif pooled_p not in ["mean", "median"]:
                lgr.critical_raise(f"pooled_p must be 'auto', 'mean', 'median' or False, got "
                                   f"{pooled_p!r}.", ValueError)
            if pooled_p:
                lgr.info("Will calculate p values for mean colocalization across Y maps. Set "
                         "'pooled_p=False' to compute p values for each Y map individually.")

        # get average prediction values of all y if requested (no-op when there is only one
        # row to begin with, e.g. a single group-difference map from Y_transform)
        if pooled_p and _n_y_rows > 1:
            for stat in _colocs_obs.keys():
                _vals = _colocs_obs[stat]
                # never average raw (bounded, non-additive) correlation coefficients --
                # pool "rho" on the Fisher-z scale regardless of r_to_z (see
                # _rho_already_z above); this pooled copy only ever feeds the p-value
                # comparison below (_get_exact_p_values), never displayed/stored itself,
                # so no back-transform is needed here
                if stat == "rho" and not _rho_already_z:
                    _vals = rho_to_z(_vals)
                if pooled_p == "median":
                    _colocs_obs[stat] = np.nanmedian(_vals, axis=0)[np.newaxis, :]
                else:
                    _colocs_obs[stat] = np.nanmean(_vals, axis=0)[np.newaxis, :]
        
        ## prepare permuted data as prerequisite for null colocalization runs
        _X_null, _Y_null, _Z_null = None, None, None
        _maps_fastpath_axes = {}  # XY -> {"data_obs", "standardize_nulls", "batch_size"}

        # case permute X/Y brain maps
        if "maps" in what:
            # efficiency nudge: permuting a much smaller "other side" instead would be
            # far cheaper (see _MAPS_IMBALANCE_WARN_* comment above). Only meaningful
            # when a single side is permuted -- maps_which=["X","Y"] has no "other
            # side" to switch to.
            _n_x_obs, _n_y_obs = len(_X_obs), len(_Y_obs)
            if (maps_which == ["X"] and _n_x_obs > _MAPS_IMBALANCE_WARN_MIN_ROWS
                    and _n_x_obs > _MAPS_IMBALANCE_WARN_RATIO * max(_n_y_obs, 1)):
                lgr.warning(
                    f"Permuting 'X' ({_n_x_obs} maps) while 'Y' has far fewer "
                    f"({_n_y_obs} maps) -- null-map cost scales with the permuted "
                    "side's row count, not the other side's. If permuting Y instead "
                    "is scientifically equivalent for your design, "
                    "permute(maps_which='Y') would be far cheaper here."
                )
            elif (maps_which == ["Y"] and _n_y_obs > _MAPS_IMBALANCE_WARN_MIN_ROWS
                    and _n_y_obs > _MAPS_IMBALANCE_WARN_RATIO * max(_n_x_obs, 1)):
                lgr.warning(
                    f"Permuting 'Y' ({_n_y_obs} maps) while 'X' has far fewer "
                    f"({_n_x_obs} maps) -- null-map cost scales with the permuted "
                    "side's row count, not the other side's. If permuting X instead "
                    "is scientifically equivalent for your design, "
                    "permute(maps_which='X') would be far cheaper here."
                )

            def _generate_normal_null_maps(XY, data_obs, standardize_nulls):
                # unchanged "normal" (non-batched) null-map generation for one axis --
                # factored out so the main loop and the double-batching fallback (below)
                # share exactly the same logic instead of two copies that could drift.
                nonlocal maps_nulls, dist_mat, _X_null, _Y_null
                # X and Y nulls must not share one memmap file
                _mm_kwargs = {}
                _mm = maps_kwargs.get("memmap_path")
                if len(maps_which) > 1 and _mm is not None and _mm is not True:
                    _mm = Path(_mm)
                    _mm_kwargs["memmap_path"] = _mm.with_name(f"{_mm.stem}_{XY}{_mm.suffix}")
                _maps_nulls, new_spin_mat = _get_null_maps(
                    data_obs=data_obs,
                    dist_mat=dist_mat,
                    parc=self._parc,
                    standardize=standardize_nulls,
                    n_perm=n_perm,
                    seed=seed,
                    n_proc=n_proc,
                    dtype=dtype,
                    verbose=verbose,
                    permute_which=XY,
                    **{**maps_kwargs, **_mm_kwargs}
                )
                maps_nulls = _maps_nulls
                # tag null maps with X/Y identity and store
                maps_nulls.null_which = XY
                self._nulls["maps_null"] = maps_nulls
                self._nulls.pop("maps_null_fastpath_info", None)
                # promote newly generated spin matrix to instance attribute for reuse
                if new_spin_mat is not None and self._parc_spin_mat is None:
                    self._parc_spin_mat = new_spin_mat

                # sort null map data into lists of length n_perm, each element being one
                # permuted array of observed values
                lgr.debug("Sorting null map data into arrays.")
                if XY == "X":
                    _X_null = maps_nulls.perm_list(dtype=self._dtype)
                    # case: xsea requested: re-sort into a list of dicts of set-wise arrays
                    if isinstance(_X_obs_arr, dict):
                        idc_set = np.array(_X_obs.index.get_level_values("set"))
                        # _inverse_idx_X maps original (set, gene) row positions to rows in
                        # the deduplicated null array generated above -- genes shared across
                        # sets are gathered from the same underlying null draw
                        _X_null = [{set_name: null[_inverse_idx_X[idc_set == set_name], :]
                                    for set_name in _X_obs_arr.keys()}
                                   for null in _X_null]
                elif XY == "Y":
                    _Y_null = maps_nulls.perm_list(dtype=self._dtype)

            # iterate map datasets to permute
            for XY in maps_which:
                lgr.info(f"Generating permuted {XY} maps.")

                # if no null maps & no distance matrix given, generate distance matrix
                # Skip for: pure spin; split+spin where sc dist_mat comes from parc.get_sc_dist_mat()
                _cx_m_check, _sc_m_check = _parse_null_method(maps_kwargs["null_method"])
                _skip_distmat = (
                    # pure spin or split+spin where sc dist_mat comes from get_sc_dist_mat()
                    (_cx_m_check in _SPIN_METHODS and (
                        _sc_m_check is None or (
                            self._parc is not None
                            and self._parc._sc_dist_mat_spec is not None
                        )
                    ))
                    # split non-spin where both component dist_mats can be lazy-loaded
                    or (_sc_m_check is not None
                        and self._parc is not None
                        and self._parc._cx_dist_mat_spec is not None
                        and self._parc._sc_dist_mat_spec is not None)
                    # dist-mat-free method (e.g. random): no dist_mat ever needed
                    or (_cx_m_check in _DISTMAT_FREE_METHODS
                        and _sc_m_check in _DISTMAT_FREE_METHODS | {None})
                )
                if _dm_options and _skip_distmat:
                    lgr.critical_raise(
                        f"maps_options {_dm_options} would have no effect: null method "
                        f"{maps_kwargs['null_method']!r} uses no distance matrix computed here "
                        "(spin or random nulls, or precomputed cortex/subcortex distance "
                        "matrices of the parcellation). To use a different one, compute it with "
                        "nispace.nulls.get_distance_matrix() and pass it as dist_mat.", TypeError)
                if maps_kwargs["null_maps"] is None and dist_mat is None and not _skip_distmat:
                    dist_mat = self._get_dist_mat(**dist_mat_kwargs)

                # get null maps, will not generate new maps if already existing and use of
                # existing is requested
                if XY=="X":
                    # xsea: gene sets are frequently redundant (e.g. GO hierarchy) -- dedupe
                    # by value before generation so a gene repeated across sets gets ONE null
                    # surrogate per permutation (reused everywhere it appears), not one
                    # independent draw per (set, gene) occurrence. `_inverse_idx_X` maps each
                    # original _X_obs row back to its row in the deduplicated frame; used below
                    # to re-expand the (smaller) null array back into per-set arrays.
                    _inverse_idx_X = None
                    if isinstance(_X_obs_arr, dict):
                        data_obs = _X_obs.drop_duplicates()
                        _, _inverse_idx_X = dedupe_rows(_X_obs.values)
                    else:
                        data_obs = _X_obs
                    standardize_nulls = True if "x" in self._zscore else False
                elif XY=="Y":
                    if Y_transform:
                        data_obs = _Y_trans_obs
                    else:
                        data_obs = _Y_obs
                    standardize_nulls = True if "y" in self._zscore else False

                # map-batched fast path: only for the side(s)/method combos where a
                # permuted row is consumed independently downstream (see maps_batch_size
                # docstring) -- otherwise, and whenever a cache hit or custom maps_nulls
                # already cover this call, fall straight through to normal generation.
                _axis_ok = (XY == "Y") or (XY == "X" and method in _COLOC_METHODS_UNIVARIATE)
                _resolved_bs = None
                _cache_hit_found = False
                if maps_kwargs["null_maps"] is None:
                    _cache_hit = _null_maps_cache_hit(
                        data_obs, self._nulls, null_maps=None,
                        use_existing=maps_kwargs.get("use_existing", True),
                        n_perm=n_perm, null_method=maps_kwargs["null_method"],
                        permute_which=XY, dtype=dtype, null_options=_null_options(maps_kwargs),
                    )
                    _cache_hit_found = _cache_hit is not None
                    if _axis_ok and not _cache_hit_found:
                        _resolved_bs = _resolve_maps_batch_size(
                            data_obs.shape[0], n_perm, data_obs.shape[1], dtype, maps_batch_size
                        )
                if (_resolved_bs is not None) and (data_obs.shape[0] > _resolved_bs):
                    _maps_fastpath_axes[XY] = {
                        "data_obs": data_obs,
                        "standardize_nulls": standardize_nulls,
                        "batch_size": _resolved_bs,
                    }
                    continue

                # about to fall through to normal (non-batched) generation for this axis --
                # e.g. a method/axis that can't be map-batched at all (X + multivariate:
                # all X rows are fit jointly per permutation, a hard mathematical
                # constraint, not an implementation gap), or batching explicitly disabled
                # via maps_batch_size=False. Warn up front, BEFORE any allocation happens,
                # if the resulting cube would be large -- NullMaps.__init__'s own >1GB
                # warning only fires AFTER the array already exists, too late to act on for
                # a genuinely prohibitive size. Skipped when a cache hit or custom
                # maps_nulls will be reused instead (no new allocation happens there).
                if maps_kwargs["null_maps"] is None and not _cache_hit_found:
                    _est_bytes = data_obs.shape[0] * n_perm * data_obs.shape[1] * np.dtype(dtype).itemsize
                    if _est_bytes > _NULLMAPS_WARN_BYTES:
                        if not _axis_ok:
                            _reason = (f"Method '{method}' fits X jointly and can't be "
                                      "batched.")
                        elif maps_batch_size is False:
                            _reason = "Batching disabled via maps_batch_size=False."
                        else:
                            _reason = "Too few rows to batch usefully."
                        lgr.warning(
                            f"Generating null maps for '{XY}' without map-batching "
                            f"(n={data_obs.shape[0]}, n_perm={n_perm}, "
                            f"n_parcels={data_obs.shape[1]}): full null-map cube "
                            f"~{_est_bytes / 1e9:.1f} GB. {_reason}"
                        )

                _generate_normal_null_maps(XY, data_obs, standardize_nulls)

            # double-batching guard: if more than one axis independently qualified for the
            # map-batched fast path in the same call (maps_which=["X","Y"] with both sides
            # large), fall back to the normal path for both -- a genuinely different,
            # nested batching design would be needed to bound memory on both axes at once,
            # not a small extension of the single-axis design here.
            if len(_maps_fastpath_axes) > 1:
                lgr.warning(
                    f"Map-batched fast path qualified for both maps_which sides "
                    f"({list(_maps_fastpath_axes.keys())}) in the same permute() call -- "
                    "not supported simultaneously. Falling back to normal (non-batched) "
                    "null-map generation for both; memory will scale with the larger side."
                )
                for XY, spec in _maps_fastpath_axes.items():
                    _generate_normal_null_maps(XY, spec["data_obs"], spec["standardize_nulls"])
                _maps_fastpath_axes = {}
            elif not _maps_fastpath_axes:
                # no fast path used this call -- make sure a marker from an earlier
                # fast-pathed permute() call on this instance can't be mistaken for
                # covering this one
                self._nulls.pop("maps_null_fastpath_info", None)
            else:
                (_fp_XY, _fp_spec), = _maps_fastpath_axes.items()
                self._nulls["maps_null"] = None
                self._nulls["maps_null_fastpath_info"] = {
                    "XY": _fp_XY, "n_rows": _fp_spec["data_obs"].shape[0],
                    "batch_size": _fp_spec["batch_size"],
                }
            
        # case permute Y groups
        if ("groups" in what) and Y_transform:
            lgr.info(f"Generating permuted Y groups.")
            Y_transform = _lower_strip_ws(Y_transform)
            group_nulls = self._get_group_nulls(
                Y_transform, n_perm=n_perm, seed=_seed_requested, n_proc=n_proc,
                groups_kwargs=groups_kwargs, memmap_path=groups_memmap_path,
                use_existing=maps_kwargs.get("use_existing", True), verbose=verbose,
                desc=f"Null transformations ({method})",
            )
            # views into the cached cube, no copy
            _Y_null = group_nulls.subset(list(_Y_trans_obs.index)).perm_list(dtype=self._dtype)

        # case permute Y groups but no comparison is provided
        elif ("groups" in what) & (not Y_transform):
            lgr.critical_raise("Provide a comparison ('Y_transform') to perform group permutation!",
                               ValueError)

        # case X Set Enrichment Analysis: permute X sets
        if "sets" in what:
            lgr.info("Generating permuted X sets.")
            if sets_X_background is None:
                sets_X_background = _X_obs.drop_duplicates(ignore_index=True).values
                lgr.warning(f"No X background dataset provided. Will use "
                            f"{sets_X_background.shape[0]} unique X maps as background.")
            else:
                if not isinstance(sets_X_background, (np.ndarray, pd.DataFrame)):
                    lgr.critical_raise(f"X background maps must be of type np.ndarray or "
                                       f"pd.DataFrame, not {type(sets_X_background)}!",
                                       TypeError)
                if sets_X_background.shape[1] != _X_obs.shape[1]:
                    lgr.critical_raise(f"X background maps of wrong shape {sets_X_background.shape}!",
                                       ValueError)
                sets_X_background = np.array(sets_X_background, dtype=dtype)
                # random sets must be drawn from unique maps (NaN-safe row dedup)
                _n_bg = sets_X_background.shape[0]
                sets_X_background = pd.DataFrame(sets_X_background).drop_duplicates().to_numpy()
                if sets_X_background.shape[0] < _n_bg:
                    lgr.warning(f"{_n_bg - sets_X_background.shape[0]} duplicate map(s) dropped from "
                                "the provided X background; random sets are drawn from unique maps.")
                lgr.info(f"Will use {sets_X_background.shape[0]} provided background maps.")
                if "x" in self._zscore:
                    lgr.info("Z-standardizing X background maps.")
                    sets_X_background = zscore_df(sets_X_background, along="rows", force_df=False)
                
            # get permuted X sets
            set_sizes = [set_X.shape[0] for set_X in _X_obs_arr.values()]
            set_names = list(_X_obs_arr.keys())
            bg_size = sets_X_background.shape[0]
            if method not in _COLOC_METHODS_UNIVARIATE and max(set_sizes) > _X_obs.shape[1]:
                lgr.warning(f"Set size ({max(set_sizes)}) exceeds parcel count "
                            f"({_X_obs.shape[1]}) -- 'sets' permutation calibration degrades "
                            "here, even with dimensionality reduction methods.")
            # get permuted indices
            # TODO (postponed 2026-10-19): optional stratified/matched draws (e.g. gene length
            # bins) -- per set, draw the observed count per stratum from that stratum's background
            # pool. Plug in here as index draws (fast-XSEA path stays unchanged, cf. shelved
            # xsea_matched_null branch); needs background map names, which are lost at the
            # np.array() conversion above. Simple option preferred: categorical labels per map.
            # Reuse in diagnostics.compare_sets()' random-pair null. See
            # _explore/compare_gene_sets/HANDOFF.md.
            rng = np.random.default_rng(seed)
            _X_null = [
                {name: rng.choice(bg_size, size=size, replace=False) 
                 for name, size in zip(set_names, set_sizes)} 
                for _ in tqdm(range(n_perm), desc="Permuting X set indices", disable=not verbose)
            ] 
            # function to get permuted data from indices. necessary to handle large X set arrays
            def _xsea_perm_data(i):
                return {name: sets_X_background[idc, :] for name, idc in _X_null[i].items()}
            
        # catch case in which xsea is performed (i.e., x array is dict) but sets are not permuted
        elif "sets" not in what and isinstance(_X_obs_arr, dict):
            lgr.info("Running X Set Enrichment Analysis (XSEA) without set permutation.")
            # function to get _X_null data, only necessary for compatibility with the above
            def _xsea_perm_data(i):
                return _X_null[i]
            
        # handle weighted XSEA
        X_weights = None
        if isinstance(_X_obs_arr, dict):
            if "weighted" in self._xsea_aggregation_method:
                if isinstance(_X_obs_arr, dict):
                    X_weights = {set_name: np.array(set_X.index.get_level_values("weight"), dtype=self._dtype) 
                                for set_name, set_X in _X_obs.groupby(level="set", sort=False)}
        
        ## pre-rank and regress
        if rank or regress_z:
            if rank:
                lgr.info("Pre-ranking X and Y (null) data.")
            if regress_z:
                lgr.info(f"Regressing {_Z_obs_arr.shape[0]} {'Y-matched ' if zy_matched else ''}Z "
                         f"maps from (null) {regress_z.upper()} data.")
            # X observed
            _X_obs_arr = _rank_regress(
                arr=_X_obs_arr, 
                rank=rank, 
                regress="x" in regress_z, 
                z=_Z_obs_arr, 
                zy_matched=zy_matched, 
                verbose=verbose
            )
            # X null
            if not ("sets" in what and isinstance(_X_obs_arr, dict)):
                _X_null = _rank_regress(
                    arr=_X_null, 
                    rank=rank, 
                    regress="x" in regress_z, 
                    z=_Z_obs_arr, 
                    zy_matched=zy_matched, 
                    verbose=verbose,
                    n_proc=n_proc
                )
            # XSEA background
            sets_X_background = _rank_regress(
                arr=sets_X_background, 
                rank=rank, 
                regress="x" in regress_z, 
                z=_Z_obs_arr, 
                zy_matched=zy_matched, 
                verbose=verbose,
            )
            # Y observed
            _Y_obs_arr = _rank_regress(
                arr=_Y_obs_arr, 
                rank=rank, 
                regress="y" in regress_z, 
                z=_Z_obs_arr, 
                zy_matched=zy_matched, 
                verbose=verbose,
            )
            # Y null
            _Y_null = _rank_regress(
                arr=_Y_null, 
                rank=rank, 
                regress="y" in regress_z, 
                z=_Z_obs_arr, 
                zy_matched=zy_matched, 
                verbose=verbose,
                n_proc=n_proc
            )
        
        ## check what permuted dataframes we have, if we dont have them, copy observed data (!)
        # (a map-batched fast path axis deliberately leaves _X_null/_Y_null at None -- its
        # permuted data was generated, just not materialized into these lists -- so it must
        # not trip this guard)
        if (not _X_null) & (not _Y_null) & (not _Z_null) & (not _maps_fastpath_axes):
            lgr.critical_raise("No permuted data generated. Supported permutations ('what') are: "
                               "'maps', 'groups', and 'sets'.",
                               ValueError)
        # X
        if not _X_null:
            _X_null = [_X_obs_arr] * n_perm
        # Y
        if not _Y_null:
            _Y_null = [_Y_trans_obs_arr if "_Y_trans_obs" in locals() else _Y_obs_arr] * n_perm
        
        ## run null colocalizations
        # function to perform colocalization for one y vector (= per subject); see NiSpace.colocalize()
        # the function was saved by NiSpace.colocalize()
        _y_colocalize = self._colocs_fun[method]
        
        # function to perform colocalization for one X/Y/Z null array
        xsea = True if isinstance(_X_null[0], dict) else False
        #n_components = self._coloc_kwargs["n_components"]
        def par_fun(X_null, Y_null, X_weights=None):
            # run colocalization
            null_colocs_list = [
                _y_colocalize(X_null, Y_null[i_y, :], X_weights)
                for i_y in range(Y_null.shape[0])
            ]
            # sort output with helper function, return as array
            null_colocs = _sort_colocs(
                method=method, 
                xsea=xsea,
                y_colocs_list=null_colocs_list, 
                n_X=len(X_null),
                n_Y=Y_null.shape[0],
                #n_components=n_components,
                return_df=False,
                dtype=dtype
            )
            # average colocalization if requested (no-op when there is only one row)
            if pooled_p and _n_y_rows > 1:
                for stat in null_colocs:
                    _vals = null_colocs[stat]
                    # same Fisher-z-before-pooling forcing as the observed side above --
                    # must match it exactly, or obs/null end up compared on different
                    # scales
                    if stat == "rho" and not _rho_already_z:
                        _vals = rho_to_z(_vals)
                    if pooled_p == "median":
                        null_colocs[stat] = np.nanmedian(_vals, axis=0)[np.newaxis, :]
                    else:
                        null_colocs[stat] = np.nanmean(_vals, axis=0)[np.newaxis, :]
            # return
            return null_colocs
        
        # xsea null aggregation fast path: for methods that score each gene independently
        # (see _COLOC_METHODS_UNIVARIATE), the per-set statistic is a plain post-hoc
        # reduction over per-gene values -- so those can be precomputed ONCE (per unique
        # gene, not per set-occurrence-per-permutation) and reused via array lookup,
        # instead of recomputing raw correlations inside `par_fun` for every permutation.
        # Restricted to single-mode "sets"/"maps"(Y) xsea calls -- see plan for rationale;
        # everything else (multivariate methods, what-combos, non-xsea) uses `par_fun` as
        # before, unchanged.
        _fast_xsea_sets = xsea and method in _COLOC_METHODS_UNIVARIATE and what == ["sets"]
        _fast_xsea_mapsY = (xsea and method in _COLOC_METHODS_UNIVARIATE
                             and what == ["maps"] and maps_which == ["Y"])

        if _fast_xsea_sets or _fast_xsea_mapsY:
            lgr.info("Using precomputed per-gene statistics for XSEA null aggregation.")
            set_names_fast = list(_X_obs_arr.keys())
            xsea_method = self._xsea_aggregation_method
            weighted = "weighted" in xsea_method

            # plain (non-xsea) per-row colocalization function, built with the exact same
            # kwargs used to build self._colocs_fun[method] -- reuses the existing, tested
            # pearson/mutualinfo/r2 numerics (incl. r_to_z handling) rather than
            # reimplementing them here
            _plain_kwargs = {k: v for k, v in self._coloc_kwargs_by_method[method].items()
                              if k not in ("rank", "regress_z", "zy_matched")}
            _plain_kwargs["xsea"] = False
            _y_colocalize_plain = _get_colocalize_fun(
                method=method, seed=seed, verbose=False, dtype=dtype, **_plain_kwargs
            )

            stat_key = None
            if _fast_xsea_sets:
                # Y is fixed (not permuted) in pure "sets" mode -- one background
                # stat matrix serves every permutation; only the drawn indices vary
                Y_fixed = _Y_null[0]  # (n_Y_rows, n_parcels), same for all i
                bg_unique, bg_inverse_idx = dedupe_rows(sets_X_background)
                stat_bg_unique = np.zeros((Y_fixed.shape[0], bg_unique.shape[0]), dtype=dtype)
                for i_y in range(Y_fixed.shape[0]):
                    res = _y_colocalize_plain(bg_unique, Y_fixed[i_y, :])
                    if stat_key is None:
                        stat_key = next(iter(res))
                    stat_bg_unique[i_y] = res[stat_key]
                stat_lookup = stat_bg_unique[:, bg_inverse_idx]  # (n_Y, bg_size)

                set_stats = []
                for set_name in set_names_fast:
                    # (n_perm, set_size) drawn background indices for this set
                    idx_matrix = np.stack([_X_null[i][set_name] for i in range(n_perm)])
                    gathered = stat_lookup[:, idx_matrix]  # (n_Y, n_perm, set_size)
                    w = X_weights[set_name] if weighted else None
                    set_stats.append(_xsea_aggregate(
                        gathered, xsea_method, weights=w, axis=-1,
                        rho_scale=(stat_key == "rho" and not _rho_already_z),
                    ))
                full = np.stack(set_stats, axis=-1).astype(dtype)  # (n_Y, n_perm, n_sets)

            else:  # _fast_xsea_mapsY: X sets fixed (observed), Y is nulled per permutation
                idc_set = np.array(_X_obs.index.get_level_values("set"))
                X_unique, inverse_idx = dedupe_rows(np.vstack(list(_X_obs_arr.values())))
                set_member_idx = {name: inverse_idx[idc_set == name] for name in set_names_fast}

                n_y_rows_null = _Y_null[0].shape[0]

                # was a bare serial "for i in range(n_perm)" loop (no Parallel(n_jobs=n_proc))
                # -- the same missing-parallelism bug found and fixed elsewhere in this file
                # (map-batched fast path), just not yet ported to this XSEA fast path. Each
                # task takes only its own Y permutation slice plus the shared X_unique array
                # (constant across all n_perm tasks -- unlike the batch_perm_list bug fixed
                # elsewhere, this is a single bare ndarray, not a list of n_perm sub-arrays,
                # so it does not carry the same per-task re-serialization risk).
                def _mapsY_fastpath_perm_fun(Y_i, X_unique_arr):
                    out = np.zeros((Y_i.shape[0], X_unique_arr.shape[0]), dtype=dtype)
                    _sk = None
                    for i_y in range(Y_i.shape[0]):
                        res = _y_colocalize_plain(X_unique_arr, Y_i[i_y, :])
                        if _sk is None:
                            _sk = next(iter(res))
                        out[i_y] = res[_sk]
                    return out, _sk

                _mapsY_perm_results = Parallel(n_jobs=n_proc)(
                    delayed(_mapsY_fastpath_perm_fun)(_Y_null[i], X_unique)
                    for i in tqdm(
                        range(n_perm), desc=f"Null colocalizations ({method}, precomputed)",
                        disable=not verbose,
                    )
                )
                stat_uniq = np.stack([r[0] for r in _mapsY_perm_results], axis=1)
                stat_key = _mapsY_perm_results[0][1]

                set_stats = []
                for set_name in set_names_fast:
                    gathered = stat_uniq[:, :, set_member_idx[set_name]]  # (n_Y, n_perm, set_size)
                    w = X_weights[set_name] if weighted else None
                    set_stats.append(_xsea_aggregate(
                        gathered, xsea_method, weights=w, axis=-1,
                        rho_scale=(stat_key == "rho" and not _rho_already_z),
                    ))
                full = np.stack(set_stats, axis=-1).astype(dtype)  # (n_Y, n_perm, n_sets)

            # pooled_p reduction, matching par_fun's post-processing exactly (no-op if
            # pooled_p is falsy or there's only one Y row to begin with)
            if pooled_p and _n_y_rows > 1:
                reducer = np.nanmedian if pooled_p == "median" else np.nanmean
                # same Fisher-z-before-pooling forcing as the non-xsea pooled_p sites
                # above -- "full" here is already the XSEA per-set aggregate (see
                # _xsea_aggregate above, which now separately guarantees the
                # gene-to-set aggregation step never averages raw rho either, via its
                # own rho_scale= param). _xsea_aggregate's rho_scale handling always
                # round-trips back to whatever scale "gathered" started on (raw when
                # _rho_already_z is False, since it z-transforms-then-back; untouched
                # when _rho_already_z is True, since rho_scale is then False and
                # gathered was already z) -- so "full"'s scale still mirrors
                # _rho_already_z exactly, same condition as every other pooled_p site
                if stat_key == "rho" and not _rho_already_z:
                    full = rho_to_z(full)
                full = reducer(full, axis=0, keepdims=True).astype(dtype)

            _colocs_null = [{stat_key: full[:, i, :]} for i in range(n_perm)]

        # map-batched fast path: generate null maps in map-batches (see
        # maps_batch_size docstring), reducing each batch to its colocalization
        # contribution immediately instead of ever materializing the full
        # (n_maps, n_perm, n_parcels) null-map cube. Handles both xsea and non-xsea;
        # for X, only reachable when method is univariate (enforced when
        # _maps_fastpath_axes was built, above).
        elif _maps_fastpath_axes:
            (_fp_XY, _fp_spec), = _maps_fastpath_axes.items()
            _fp_seed_base = seed if seed is not None else np.random.randint(0, 2**32 - 1)
            _fp_maps_kwargs = {k: v for k, v in maps_kwargs.items()
                                if k not in ("nispace_nulls", "use_existing", "null_maps")}
            # pre-flight size estimate, logged before any generation work starts: the full
            # (n_rows, n_perm, n_parcels) null-map cube this call is avoiding, and the
            # bounded per-batch footprint it's using instead
            _fp_n_rows = _fp_spec["data_obs"].shape[0]
            _fp_n_parcels = _fp_spec["data_obs"].shape[1]
            _fp_bs = _fp_spec["batch_size"]
            _fp_itemsize = np.dtype(dtype).itemsize
            _fp_full_gb = _fp_n_rows * n_perm * _fp_n_parcels * _fp_itemsize / 1e9
            _fp_batch_gb = _fp_bs * n_perm * _fp_n_parcels * _fp_itemsize / 1e9
            _fp_n_batches = -(-_fp_n_rows // _fp_bs)
            lgr.info(
                f"Map-batched null colocalization for '{_fp_XY}' (n={_fp_n_rows}, "
                f"n_perm={n_perm}, n_parcels={_fp_n_parcels}): full null-map cube would be "
                f"~{_fp_full_gb:.1f} GB; using {_fp_n_batches} batch(es) of size {_fp_bs} "
                f"(~{_fp_batch_gb:.1f} GB peak per batch)."
            )

            if _fp_XY == "Y":
                n_x_fastpath = len(_X_null[0]) if xsea else _X_null[0].shape[0]
                n_y_total = _fp_spec["data_obs"].shape[0]
                null_colocs_list_per_perm = [[None] * n_y_total for _ in range(n_perm)]
                n_batches_est = -(-n_y_total // _fp_spec["batch_size"])

                # NOTE: each task below must receive only its OWN permutation's slice
                # (Y_batch_i, X_for_perm), never the full batch_perm_list -- passing the
                # whole per-batch list (up to the full ~batch-size*n_perm*n_parcels array)
                # into a `delayed()` call means joblib re-serializes/ships it to a worker
                # on every one of the n_perm dispatches, not once. This was a real bug
                # (found via real usage: a job that ran in 20s unbatched took so long
                # batched that loky workers were killed for excessive memory/timeouts) --
                # slicing here, in the parent process, exactly mirrors how the old
                # unbatched path passes only `_X_null[i], _Y_null[i]` per task.
                def _y_fastpath_perm_fun(Y_batch_i, X_for_perm):
                    return [
                        _y_colocalize(X_for_perm, Y_batch_i[j, :], X_weights)
                        for j in range(Y_batch_i.shape[0])
                    ]

                for _b, (row_start, row_end, batch_nm) in enumerate(_iter_null_map_batches(
                    data_obs=_fp_spec["data_obs"], batch_size=_fp_spec["batch_size"],
                    seed_base=_fp_seed_base, nispace_nulls=self._nulls,
                    standardize=_fp_spec["standardize_nulls"], n_perm=n_perm,
                    dist_mat=dist_mat, parc=self._parc, permute_which="Y", dtype=dtype,
                    n_proc=n_proc, verbose=verbose, **_fp_maps_kwargs,
                )):
                    lgr.info(f"Starting batch {_b + 1}/{n_batches_est} (Y rows {row_start}-{row_end}).")
                    batch_perm_list = batch_nm.perm_list(dtype=self._dtype)
                    if rank or regress_z:
                        # only slice Z if it will actually be read (zy_matched's z[i]
                        # indexing, gated on regress="y"/"x" in _rank_regress below) --
                        # _Z_obs_arr can be a 0-d array (np.array(None)) when no Z was
                        # ever provided, so its .shape must not be touched otherwise
                        z_batch = _Z_obs_arr
                        if (zy_matched and regress_z and _Z_obs_arr.ndim > 0
                                and _Z_obs_arr.shape[0] > 1):
                            z_batch = _Z_obs_arr[row_start:row_end]
                        batch_perm_list = _rank_regress(
                            arr=batch_perm_list, rank=rank, regress="y" in regress_z,
                            z=z_batch, zy_matched=zy_matched, verbose=False, n_proc=n_proc,
                        )
                    batch_results = Parallel(n_jobs=n_proc)(
                        delayed(_y_fastpath_perm_fun)(
                            batch_perm_list[i],
                            _xsea_perm_data(i) if xsea else _X_null[i],
                        )
                        for i in tqdm(
                            range(n_perm),
                            desc=f"Null colocalizations ({method}, {n_proc} proc)",
                            disable=not verbose,
                        )
                    )
                    for i, results_for_i in enumerate(batch_results):
                        for j, res in enumerate(results_for_i):
                            null_colocs_list_per_perm[i][row_start + j] = res

                _colocs_null = []
                for i in range(n_perm):
                    null_colocs = _sort_colocs(
                        method=method, xsea=xsea, y_colocs_list=null_colocs_list_per_perm[i],
                        n_X=n_x_fastpath, n_Y=n_y_total, return_df=False, dtype=dtype,
                    )
                    if pooled_p and _n_y_rows > 1:
                        for stat in null_colocs:
                            _vals = null_colocs[stat]
                            if stat == "rho" and not _rho_already_z:
                                _vals = rho_to_z(_vals)
                            if pooled_p == "median":
                                null_colocs[stat] = np.nanmedian(_vals, axis=0)[np.newaxis, :]
                            else:
                                null_colocs[stat] = np.nanmean(_vals, axis=0)[np.newaxis, :]
                    _colocs_null.append(null_colocs)

            else:  # _fp_XY == "X" -- only reachable for method in _COLOC_METHODS_UNIVARIATE
                n_x_total = _fp_spec["data_obs"].shape[0]
                if xsea:
                    set_names_fast = list(_X_obs_arr.keys())
                    xsea_method = self._xsea_aggregation_method
                    weighted = "weighted" in xsea_method
                    idc_set = np.array(_X_obs.index.get_level_values("set"))
                    # _fp_spec["data_obs"] is the deduped-unique-gene frame set up when
                    # this axis's data_obs was first assembled (XY=="X" branch above);
                    # re-derive the same (set,gene) -> unique-row mapping
                    _, _inverse_idx_fastpath = dedupe_rows(_X_obs.values)
                    set_member_idx = {name: _inverse_idx_fastpath[idc_set == name]
                                      for name in set_names_fast}
                    _plain_kwargs = {k: v for k, v in self._coloc_kwargs_by_method[method].items()
                                      if k not in ("rank", "regress_z", "zy_matched")}
                    _plain_kwargs["xsea"] = False
                    _y_colocalize_fastpath = _get_colocalize_fun(
                        method=method, seed=seed, verbose=False, dtype=dtype, **_plain_kwargs
                    )
                else:
                    _y_colocalize_fastpath = _y_colocalize

                n_y_rows_fastpath = _Y_null[0].shape[0]
                stat_key = None
                stat_full = None
                n_batches_est = -(-n_x_total // _fp_spec["batch_size"])

                # see the analogous NOTE in the Y-branch above: pass only this task's own
                # slice (X_batch_i, Y_null_i), never the full batch_perm_list -- that was
                # the actual cause of the reported "massive" slowdown, not batching itself.
                def _x_fastpath_perm_fun(X_batch_i, Y_null_i):
                    return [
                        _y_colocalize_fastpath(X_batch_i, Y_null_i[i_y, :])
                        for i_y in range(n_y_rows_fastpath)
                    ]

                for _b, (row_start, row_end, batch_nm) in enumerate(_iter_null_map_batches(
                    data_obs=_fp_spec["data_obs"], batch_size=_fp_spec["batch_size"],
                    seed_base=_fp_seed_base, nispace_nulls=self._nulls,
                    standardize=_fp_spec["standardize_nulls"], n_perm=n_perm,
                    dist_mat=dist_mat, parc=self._parc, permute_which="X", dtype=dtype,
                    n_proc=n_proc, verbose=verbose, **_fp_maps_kwargs,
                )):
                    lgr.info(f"Starting batch {_b + 1}/{n_batches_est} (X rows {row_start}-{row_end}).")
                    batch_perm_list = batch_nm.perm_list(dtype=self._dtype)
                    if rank or regress_z:
                        # only slice Z if it will actually be read (zy_matched's z[i]
                        # indexing, gated on regress="y"/"x" in _rank_regress below) --
                        # _Z_obs_arr can be a 0-d array (np.array(None)) when no Z was
                        # ever provided, so its .shape must not be touched otherwise
                        z_batch = _Z_obs_arr
                        if (zy_matched and regress_z and _Z_obs_arr.ndim > 0
                                and _Z_obs_arr.shape[0] > 1):
                            z_batch = _Z_obs_arr[row_start:row_end]
                        batch_perm_list = _rank_regress(
                            arr=batch_perm_list, rank=rank, regress="x" in regress_z,
                            z=z_batch, zy_matched=zy_matched, verbose=False, n_proc=n_proc,
                        )
                    batch_results = Parallel(n_jobs=n_proc)(
                        delayed(_x_fastpath_perm_fun)(batch_perm_list[i], _Y_null[i])
                        for i in tqdm(
                            range(n_perm),
                            desc=f"Null colocalizations ({method}, {n_proc} proc)",
                            disable=not verbose,
                        )
                    )
                    for i, results_for_i in enumerate(batch_results):
                        for i_y, res in enumerate(results_for_i):
                            if stat_key is None:
                                stat_key = next(iter(res))
                                stat_full = np.zeros((n_y_rows_fastpath, n_perm, n_x_total),
                                                     dtype=dtype)
                            stat_full[i_y, i, row_start:row_end] = res[stat_key]

                if xsea:
                    set_stats = []
                    for set_name in set_names_fast:
                        gathered = stat_full[:, :, set_member_idx[set_name]]
                        w = X_weights[set_name] if weighted else None
                        set_stats.append(_xsea_aggregate(
                            gathered, xsea_method, weights=w, axis=-1,
                            rho_scale=(stat_key == "rho" and not _rho_already_z),
                        ))
                    full = np.stack(set_stats, axis=-1).astype(dtype)
                else:
                    full = stat_full

                if pooled_p and _n_y_rows > 1:
                    reducer = np.nanmedian if pooled_p == "median" else np.nanmean
                    if stat_key == "rho" and not _rho_already_z:
                        full = rho_to_z(full)
                    full = reducer(full, axis=0, keepdims=True).astype(dtype)

                _colocs_null = [{stat_key: full[:, i, :]} for i in range(n_perm)]

        # run in parallel
        elif not xsea:
            _colocs_null = Parallel(n_jobs=n_proc)(
                delayed(par_fun)(_X_null[i], _Y_null[i])
                for i in tqdm(
                    range(n_perm),
                    desc=f"Null colocalizations ({method}, {n_proc} proc)", disable=not verbose
                )
            )
        else:
            _colocs_null = Parallel(n_jobs=n_proc)(
                delayed(par_fun)(_xsea_perm_data(i), _Y_null[i], X_weights)
                for i in tqdm(
                    range(n_perm),
                    desc=f"Null colocalizations ({method}, {n_proc} proc)", disable=not verbose
                )
            )
            
        ## calculate exact p values
        # get values
        p_data, p_tails_resolved = _get_exact_p_values(
            method=method,
            xsea_aggr=self._xsea_aggregation_method if xsea else None,
            colocs_obs=_colocs_obs,
            colocs_null=_colocs_null,
            p_tails=p_tails,
            verbose=verbose,
            dtype=dtype
        )
        # to dataframe
        for stat in p_data.keys():
            # column names
            if p_data[stat].shape[1] == 1:
                cols = [stat]
            elif p_data[stat].shape[1] == _X_obs.shape[0]:
                cols = _X_obs.index
            elif isinstance(_X_obs_arr, dict) and p_data[stat].shape[1] == len(_X_obs_arr):
                cols = list(_X_obs_arr.keys())
            else:
                lgr.critical_raise(f"p value array of wrong shape ({p_data[stat].shape})!",
                                   ValueError)
            # index names
            if (pooled_p in ["mean", "median"]) and (_n_y_rows > 1):
                rows = [pooled_p]
            elif "_Y_trans_obs" in locals():
                rows = _Y_trans_obs.index
            else:
                rows = _Y_obs.index
            p_data[stat] = pd.DataFrame(p_data[stat], columns=cols, index=rows)
        
        # save and return
        if store:    
            perm = "".join(what).replace("maps", "".join(maps_which)+"maps")
            # maps null method as key field, so results of several null methods coexist
            null_label = None
            if "maps" in what:
                _nm = maps_kwargs["null_method"]
                # a cx/sc tuple is collapsed to one side for non-combined parcellations
                # (as in _get_null_maps)
                if maps_nulls is None and isinstance(_nm, tuple) and \
                    not (self._parc is not None and self._parc._is_combined):
                    _lvl = self._parc._level if self._parc is not None else None
                    _nm = _nm[1] if _lvl == "subcortex" else _nm[0]
                null_label = _maps_null_label(_nm, null_maps=maps_nulls)
            for stat in p_data:
                df_str = _get_df_string(
                    "p",
                    xdimred=X_reduction,
                    ytrans=Y_transform,
                    method=method,
                    stat=stat,
                    xsea=xsea,
                    perm=perm,
                    null=null_label,
                    pooled_p=pooled_p,
                )
                self._p_colocs[df_str] = p_data[stat]
            df_str = _get_df_string(
                "null",
                xdimred=X_reduction,
                ytrans=Y_transform,
                method=method,
                xsea=xsea,
                perm=perm,
                null=null_label,
                pooled_p=pooled_p,
            )
            self._nulls["_colocs"][df_str] = _colocs_null
            self._nulls[f"p_tails_{df_str}"] = p_tails_resolved
            self._set_last(
                method=method,
                X_reduction=X_reduction,
                Y_transform=Y_transform,
                xsea=xsea,
                rank=rank,
                zy_matched=zy_matched,
                regress_z=regress_z,
                perm=perm,
                pooled_p=pooled_p,
            )
            if null_label is not None:
                self._set_last(maps_method=null_label)
            ## return
            return self
        else:
            if force_dict or len(p_data) > 1:
                return p_data, _colocs_null
            else:
                k = list(p_data.keys())[0]
                # null colocalizations: one {stat: array} per permutation
                return p_data[k], ([c[k] for c in _colocs_null] if isinstance(_colocs_null, list)
                                   else _colocs_null[k])

    def _permute_pasta(self, method, X_reduction, Y_transform, rank, zy_matched, regress_z,
                       X_obs, Y_obs, maps_which, pasta_kwargs, dist_mat, dist_mat_kwargs, p_tails,
                       pooled_p, n_perm_given, memmap_path, seed, n_proc, store, force_dict):
        """permute(what="maps", maps_method="pasta"): PaSTA p-values (stats.pasta.pasta_p)
        stored under the maps-permutation key with null field "pasta". No null distribution
        is created."""
        lgr.info("Testing colocalizations with PaSTA (parametric spatial correlation test; "
                 "Liu & Zalesky, 2027) instead of null maps.")
        if regress_z:
            lgr.critical_raise(
                f"maps_method='pasta' cannot test colocalizations with Z regressed out "
                f"(regress_z='{regress_z}'). Use null maps for (semi-)partial correlations.",
                ValueError)
        ignored = [name for name, given in (
            ("n_perm", n_perm_given),
            ("pooled_p", pooled_p not in ("auto", None, False)),
            ("memmap_path", memmap_path is not None),
        ) if given]
        if ignored:
            lgr.info(f"PaSTA uses no permutations; ignoring {', '.join(ignored)}.")
        _pool_hint = ("To test the mean colocalization across Y maps, test the mean Y map "
                      "instead: NiSpace(..., standardize='xyz') (Y z-scored per map), then "
                      "transform_y('mean(y)'), colocalize('pearson') and permute('maps', "
                      "maps_method='pasta'). The stored colocalization is then the "
                      "correlation with the mean map.")
        if pooled_p not in ("auto", None, False):
            lgr.warning(f"PaSTA gives one p-value per Y × X pair; pooled_p is not applied. "
                        f"{_pool_hint}")
        elif len(Y_obs) > 1:
            lgr.info(f"PaSTA: one p-value per Y × X pair. {_pool_hint}")

        pasta_kwargs = dict(pasta_kwargs)
        k = pasta_kwargs.pop("k", 1.0)
        try:
            k = float(k)
        except (TypeError, ValueError):
            lgr.critical_raise(f"maps_options['k'] must be a number in [0, 1], got {k!r}.", ValueError)
        if not 0 <= k <= 1:
            lgr.critical_raise(f"maps_options['k'] must be in [0, 1], got {k}.", ValueError)
        hemi = pasta_kwargs.pop("hemi", None)
        coords = pasta_kwargs.pop("coords", None)
        use_dist_mat = pasta_kwargs.pop("use_dist_mat", False)
        labels = X_obs.columns

        # coordinates
        if coords is None:
            if self._parc is None:
                lgr.critical_raise(
                    "maps_method='pasta' needs parcel coordinates: provide a parcellation "
                    "(NiSpace(parcellation=...)) or maps_options={'coords': <array (n_parcels, 3)>}.",
                    ValueError)
            coords = self._parc.get_centroids()
        coords = np.asarray(coords, dtype=float)
        if coords.shape != (len(labels), 3):
            lgr.critical_raise(
                f"PaSTA coordinates have shape {coords.shape}, expected ({len(labels)}, 3).",
                ValueError)

        # hemispheres
        if hemi is None:
            if self._parc is not None and list(labels) == [str(l) for l in self._parc.get_labels()]:
                # label prefixes, else the image's majority side (logged by the parcellation);
                # bilateral (L/R averaged) parcellations: None everywhere -> one "hemisphere"
                hemi = self._parc.get_parcel_hemi()
                if getattr(self._parc, "_bilateral", False):
                    hemi = None
            else:
                hemi = hemi_from_labels(labels)
                if all(h is None for h in hemi):
                    lgr.critical_raise(
                        "maps_method='pasta': cannot tell the hemispheres from the parcel labels "
                        "(no 'hemi-L'/'hemi-R' prefixes) without a parcellation. Pass maps_options={'hemi': ...}: "
                        "an array with 'L', 'R' or None per parcel, or 'L'/'R' if all data are "
                        "from one hemisphere.", ValueError)
        elif isinstance(hemi, pd.Series):
            hemi = hemi.reindex(labels).to_numpy(dtype=object)
        try:
            hemi = None if hemi is None else _parse_pasta_hemi(hemi, len(labels))
        except ValueError as e:
            lgr.critical_raise(f"maps_options['hemi']: {e}", ValueError)
        if hemi is not None:
            n_l, n_r = int((hemi == "L").sum()), int((hemi == "R").sum())
            n_none = len(hemi) - n_l - n_r
            if n_none:
                lgr.info(f"{n_none} parcel(s) without a hemisphere are left out of the PaSTA "
                         "test; the stored colocalizations include them.")
            mode = "bilateral" if (n_l and n_r) else "single"
        else:
            mode = "single"
        if mode == "bilateral":
            lgr.info(f"Bilateral PaSTA: tests within each hemisphere ({n_l} left, {n_r} right "
                     f"parcels) and combines them, assuming correlation k = {k} between the "
                     "hemispheres' test statistics. P-values test the combined "
                     "within-hemisphere correlation.")
        else:
            lgr.info("Single-hemisphere PaSTA on all parcels.")

        # optional distance matrix instead of Euclidean distances between centroids
        D = None
        if dist_mat is not None or use_dist_mat:
            D = dist_mat if dist_mat is not None else self._get_dist_mat(**dist_mat_kwargs)
            if isinstance(D, (tuple, list, dict)) or np.asarray(D).shape != (len(labels),) * 2:
                lgr.critical_raise(
                    "PaSTA needs one (n_parcels, n_parcels) distance matrix; this "
                    "parcellation's distance matrix is split (e.g. per hemisphere). Use the "
                    "default Euclidean distances between centroids.", ValueError)
            lgr.info("Using the distance matrix instead of Euclidean distances.")
        if seed is not None and "random_state" not in pasta_kwargs:
            pasta_kwargs["random_state"] = int(seed)

        # p tail
        if isinstance(p_tails, dict):
            p_tails = p_tails.get("rho", "two")
        p_tails = p_tails or "two"

        p, det = pasta_p(
            np.asarray(X_obs, dtype=float), np.asarray(Y_obs, dtype=float), coords, hemi=hemi,
            method=method, k=k, p_tails=p_tails, D=D, n_proc=n_proc or 1,
            return_details=True, **pasta_kwargs)

        # report
        ok = det["status"] == "ok"
        if ok.any():
            nef = det["nef_hemi"][ok] if mode == "bilateral" else det["nef"][ok]
            lgr.info(f"PaSTA effective sample size{' per hemisphere' if mode == 'bilateral' else ''}: "
                     f"median {np.median(nef):.1f} (range {np.min(nef):.1f}-{np.max(nef):.1f}) "
                     f"of {len(labels)} parcels.")
        bad = np.argwhere(~ok)
        if len(bad):
            def _pair(i_y, i_x):
                return f"'{Y_obs.index[i_y]}' × '{X_obs.index[i_x]}'"
            neff = [(i, j) for i, j in bad if det["status"][i, j] == "neff"]
            err = [(i, j) for i, j in bad if det["status"][i, j] == "error"]
            if neff:
                lim = "3 in a hemisphere" if mode == "bilateral" else "2"
                lgr.warning(
                    f"PaSTA: effective sample size <= {lim} for {len(neff)} map pair(s), p = NaN "
                    f"(e.g. {', '.join(_pair(i, j) for i, j in neff[:3])}). Too few parcels or "
                    "too smooth maps for this test.")
            if err:
                lgr.warning(
                    f"PaSTA failed for {len(err)} map pair(s), p = NaN "
                    f"(e.g. {_pair(*err[0])}: {det['msg'][err[0][0], err[0][1]]}).")

        p_df = pd.DataFrame(p, index=Y_obs.index, columns=X_obs.index, dtype=self._dtype)
        p_data = {"rho": p_df}
        if store:
            perm = "".join(maps_which).lower() + "maps"
            self._p_colocs[_get_df_string(
                "p", xdimred=X_reduction, ytrans=Y_transform, method=method, stat="rho",
                xsea=False, perm=perm, null="pasta", pooled_p=False)] = p_df
            self._set_last(method=method, X_reduction=X_reduction, Y_transform=Y_transform,
                           xsea=False, rank=rank, zy_matched=zy_matched, regress_z=regress_z,
                           perm=perm, pooled_p=False, maps_method="pasta")
            return self
        return p_data if force_dict else p_df


    # CORRECT ======================================================================================

    def correct_p(self, mc_method="fdr_bh",
                  mc_alpha=0.05, mc_dimension="array", coloc_method=None, store=True, verbose=None):
        """
        Apply a multiple-comparisons correction to the uncorrected p-values
        previously computed by :meth:`permute`, storing the corrected result
        under its own key (so several ``mc_method`` corrections of the same
        permutation result can coexist and be retrieved separately via
        :meth:`get_p_values`/:meth:`get_corrected_p_values`).

        Parameters
        ----------
        mc_method : str, default "fdr_bh"
            Correction method; the aliases in parentheses are accepted too.

            *Empirical methods* (computed by NiSpace itself):

            * ``"meff_galwey"`` (alias ``"meff"``, ``"meffgalwey"``) --
              approximate FWER: Šidák correction using an effective number of
              independent tests estimated from the eigenvalues of X's (and, for
              ``mc_dimension="array"`` with multiple Y rows, also Y's)
              correlation matrix. X is ranked for rank-based colocalization
              methods and residualized on Z if the colocalization regressed Z
              out. For XSEA, Meff is estimated from the per-set mean maps.
              :cite:`galwey2009`

              Meff is a heuristic and does **not** strictly control the FWER:
              with many correlated maps it underestimates the number of tests.
              On 29 PET maps the empirical FWER was 0.07--0.14 at
              ``mc_alpha=0.05``; on the same data, the probability of two or more
              false positives stayed below 0.05. It also ignores the sign of map correlations,
              so it is more liberal for one-sided tests.
              For a stated guarantee in the same range, use ``"kminP"``.
            * ``"meff_li_ji"`` (alias ``"meff_liji"``, ``"meffliji"``) -- FWER:
              same Šidák scheme, with an alternative eigenvalue-based
              effective-N estimator. :cite:`liji2005`
            * ``"maxT"`` (alias ``"maxt"``) -- FWER: single-step max-statistic
              correction from the permutation null computed by :meth:`permute`
              (requires the null colocalizations to still be available, i.e.
              not dropped via ``save_nulls=False``). Compares *raw* statistics
              across X columns, so it assumes their null distributions are on a
              comparable scale; a warning is logged when their widths differ by
              more than 3x. **Not recommended for XSEA** with sets of different
              sizes: set-level nulls narrow with set size, so the smallest sets
              absorb the whole error budget -- use ``"minP"``/``"step_minP"``.
              :cite:`westfall1993`
            * ``"step_maxT"`` (alias ``"step_maxt"``, ``"stepmaxt"``) -- FWER:
              step-down variant of ``"maxT"``, at least as powerful. Same
              requirements and caveats. :cite:`westfall1993`
            * ``"minP"`` (alias ``"minp"``, ``"min_p"``) -- FWER: single-step
              min-p correction: like ``"maxT"``, but the family extreme is taken
              over per-column permutation p-values instead of raw statistics,
              so every column gets an equal share of the error budget
              regardless of its null's scale, location or shape. Same
              null-availability requirement as ``"maxT"``. Resolution is limited
              by ``n_perm``: roughly ``2 * n_X / mc_alpha`` permutations
              (two-tailed) are needed for independent columns, and a warning is
              logged when no column can reach significance -- for very large
              families (e.g. thousands of gene sets), ``"fdr_bh"`` is usually
              the practical choice. :cite:`westfall1993`
            * ``"step_minP"`` (alias ``"step_minp"``, ``"stepminp"``) -- FWER:
              step-down variant of ``"minP"``, at least as powerful.
              :cite:`westfall1993`
            * ``"kminP"`` (alias ``"kminp"``; ``"kminP(<n>)"`` for another
              ``n``) -- generalized FWER: single-step min-P where each
              permutation contributes its (n+1)-th smallest per-test p-value.
              Controls the probability of more than ``n`` (default 1) false
              positives (the k-FWER with k = n+1, :cite:`lehmann2005`): with
              probability at least ``1 - mc_alpha``, at most ``n`` of the
              significant tests are false positives -- a statement about the
              set of significant tests, not about which one. Between FWER
              (``"minP"`` = ``"kminP(0)"``) and FDR; each test's decision
              depends only on its own p-value and the joint null. The
              single-step common-quantile procedure of :cite:`dudoit2008`
              (Procedure 3.19), i.e. the k-max procedure of :cite:`romano2007`
              with p-values as statistics; see
              :func:`~nispace.stats.misc.kminP_correction`. Same
              null-availability requirement as ``"minP"``. Stored and retrieved
              under the canonical name ``"kminP(<n>)"``.

            *Classical methods* (passed to
            ``statsmodels.stats.multitest.multipletests``, operate on the
            uncorrected p-values only):

            * ``"bonferroni"`` (alias ``"bonf"``) -- FWER.
            * ``"sidak"`` -- FWER.
            * ``"holm"`` -- FWER, step-down Bonferroni.
            * ``"holm-sidak"`` (alias ``"holmsidak"``) -- FWER, step-down Šidák.
            * ``"simes-hochberg"`` (alias ``"simeshochberg"``) -- FWER, step-up.
            * ``"hommel"`` -- FWER.
            * ``"fdr_bh"`` (default; alias ``"fdr"``, ``"fdrbh"``) -- FDR,
              Benjamini-Hochberg. :cite:`benjamini1995` Controls the expected
              proportion of false positives among the significant tests, and the
              FWER when no test has a true effect.
            * ``"fdr_by"`` (alias ``"fdrby"``) -- FDR, Benjamini-Yekutieli
              (valid under arbitrary dependence).
            * ``"fdr_tsbh"`` (alias ``"fdrtsbh"``) -- FDR, two-stage
              Benjamini-Hochberg.
            * ``"fdr_tsbky"`` (alias ``"fdrtsbky"``) -- FDR, two-stage
              Benjamini-Krieger-Yekutieli.

        mc_alpha : float, default 0.05
            Alpha threshold used by the correction.
        mc_dimension : str, default "array"
            Axis over which to correct: ``"array"`` (jointly across all X x Y
            comparisons), ``"x"``/``"columns"`` (per X column), or
            ``"y"``/``"rows"`` (per Y row). Not all combinations are supported by
            every method -- e.g. ``"maxT"``/``"step_maxT"``/``"minP"``/
            ``"step_minP"``/``"kminP"`` don't support per-column correction and treat
            ``"array"`` as per-Y-row, and for the ``meff`` methods with multiple Y
            rows, ``"array"`` applies a joint X x Y correction that is only
            meaningful when the Y rows are related entities examined together
            (e.g. several disorders' effect-size maps); use ``mc_dimension="y"``
            for independent per-Y-row correction (e.g. individual-subject maps).
        coloc_method : str, optional
            Restrict correction to p-values from one colocalization method
            (useful when several methods' results are stored at once). Defaults
            to correcting all stored uncorrected p-values.
        store : bool, default True
            Store the corrected p-values on the object, and remember
            ``mc_method`` as the "last used" correction (read by
            :meth:`get_corrected_p_values`, :meth:`plot`).
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        NiSpace or dict of pandas.DataFrame
            ``self`` if ``store=True`` (default), else the corrected p-values keyed by
            their internal storage key string.

        """
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)
        lgr.info("*** NiSpace.correct_p() - Correct p values for multiple comparisons. ***")

        # list of all p-value df keys, only uncorrected p-values
        p_strs = [k for k in self._p_colocs if "mc-none" in k]
        if coloc_method is not None:
            p_strs = [s for s in p_strs if f"coloc-{coloc_method}" in s]

        # resolve mc method name (aliases → canonical)
        mc_method = _get_correct_mc_method(mc_method)
        lgr.info(f"Correction method: '{mc_method}', alpha: {mc_alpha}, dimension: '{mc_dimension}'.")

        # mc_dimension → how
        if mc_dimension in ["x", "X", "c", "col", "cols", "column", "columns"]:
            how = "c"
        elif mc_dimension in ["y", "Y", "r", "row", "rows"]:
            how = "r"
        else:
            how = "a"

        # key suffix (strips _ and - so it's safe as a key fragment)
        mc_key = mc_method.replace("_", "").replace("-", "").lower()

        p_corr = dict()

        # null-distribution-based corrections have nothing to work with for PaSTA p-values
        _needs_nulls = (mc_method in {"maxT", "step_maxT", "minP", "step_minP"}
                        or _parse_kminp(mc_method) is not None)
        if _needs_nulls:
            p_pasta = [s for s in p_strs if _parse_df_string(s).get("null") == "pasta"]
            if p_pasta:
                p_strs = [s for s in p_strs if s not in p_pasta]
                msg = (f"'{mc_method}' needs null distributions, which PaSTA "
                       "(maps_method='pasta') does not produce. Use e.g. 'fdr_bh', 'holm' or "
                       "'bonferroni' for PaSTA p-values.")
                if not p_strs:
                    lgr.critical_raise(msg, ValueError)
                lgr.warning(msg + f" Skipping {len(p_pasta)} PaSTA result(s).")

        if _is_empirical_mc(mc_method):
            for p_str in p_strs:
                fields   = _parse_df_string(p_str)
                xdimred  = _parse_bool(fields.get("xdimred", False))
                ytrans   = _parse_bool(fields.get("ytrans", False))
                coloc    = fields.get("coloc")
                stat     = fields.get("stat")
                xsea     = _parse_bool(fields.get("xsea", False))
                perm     = fields.get("perm")
                pooled   = _parse_bool(fields.get("pooled", False))

                p_str_mc = p_str.replace("mc-none", f"mc-{mc_key}")
                p_values = self._p_colocs[p_str]

                # ── Meff + Sidak ──────────────────────────────────────────────
                if mc_method in {"meff_galwey", "meff_li_ji"}:
                    if how == "c":
                        lgr.warning("mc_dimension='x'/'c' is not meaningful for 'meff' "
                                    "(Meff is defined over X maps). Ignoring.")
                    meff_variant = "galwey" if mc_method == "meff_galwey" else "li_ji"
                    with _quiet():
                        X_data = np.array(self.get_x(X_reduction=xdimred), dtype=float)
                    # Meff from the maps as the colocalization saw them: ranked for rank-based
                    # methods (spearman), with Z regressed out if colocalize() did so
                    _ckw = self._coloc_kwargs_by_method.get(coloc, {})
                    _rank = bool(_ckw.get("rank", False))
                    _regress_z = _ckw.get("regress_z") or ""
                    _Z_arr = None
                    if _regress_z and self._Z is not None:
                        _Z_arr = np.array(self._Z, dtype=float)
                        if _rank:
                            _Z_arr = rank2d(_Z_arr.T).T
                    _regress_x = "x" in _regress_z and _Z_arr is not None
                    X_data = _rank_regress(arr=X_data, rank=_rank, regress=_regress_x, z=_Z_arr,
                                           verbose=False)
                    if _rank or _regress_x:
                        lgr.info(f"Meff computed on {'ranked ' if _rank else ''}X maps"
                                 f"{' with Z regressed out' if _regress_x else ''}, as in the "
                                 f"'{coloc}' colocalization.")
                    # for XSEA: use per-set mean map so Meff reflects set-level independence
                    if xsea and hasattr(self._X.index, "get_level_values"):
                        set_labels = self._X.index.get_level_values("set")
                        X_data = np.array(
                            pd.DataFrame(X_data, index=self._X.index)
                            .groupby(set_labels).mean()
                        )
                    meff_x = compute_meff(X_data, method=meff_variant)
                    lgr.info(f"Meff_X ({meff_variant}) = {meff_x:.2f} "
                             f"(from {X_data.shape[0]} maps).")

                    n_y_rows = p_values.shape[0]
                    if how == "a" and n_y_rows > 1:
                        # joint correction across X and Y: meff_total = meff_X * meff_Y
                        with _quiet():
                            Y_data = np.array(self.get_y(Y_transform=ytrans), dtype=float)
                        _regress_y = "y" in _regress_z and _Z_arr is not None
                        Y_data = _rank_regress(arr=Y_data, rank=_rank, regress=_regress_y, z=_Z_arr,
                                               zy_matched=bool(_ckw.get("zy_matched", False)),
                                               verbose=False)
                        meff_y = compute_meff(Y_data, method=meff_variant)
                        meff = meff_x * meff_y
                        lgr.info(f"Meff_Y ({meff_variant}) = {meff_y:.2f} "
                                 f"(from {n_y_rows} maps). Meff_total = {meff:.2f}.")
                        lgr.warning(
                            f"Joint Meff correction (Meff_X × Meff_Y = {meff:.2f}) assumes all "
                            "Y maps are related entities examined together (e.g., disorder effect "
                            "size maps). It is NOT valid for individual subject maps. "
                            "Use mc_dimension='y' for independent per-Y correction."
                        )
                    else:
                        meff = meff_x

                    p_corr[p_str_mc], _ = meff_sidak_correction(
                        p_values, meff=meff, alpha=mc_alpha, dtype=self._dtype
                    )

                # ── Max-T / Min-P family-wise corrections (+ step-down variants) ──
                elif (mc_method in {"maxT", "step_maxT", "minP", "step_minP"}
                      or _parse_kminp(mc_method) is not None):
                    # these correct across X (columns) per Y row -- override "array" default
                    if how == "c":
                        lgr.critical_raise(
                            f"mc_dimension='x' (per-X column) is not supported for {mc_method}. "
                            "Use mc_dimension='y' (per-Y row, also used for the 'array' default).",
                            ValueError
                        )
                    elif how == "a":
                        lgr.info("mc_dimension not explicitly set to 'y'; defaulting to per-Y "
                                 f"(across X) for {mc_method}.")
                    # get null key and null colocs
                    null_str = _get_df_string(
                        "null", xdimred=xdimred, ytrans=ytrans,
                        method=coloc, xsea=xsea, perm=perm, null=fields.get("null"),
                        pooled_p=pooled,
                    )
                    if null_str not in self._nulls["_colocs"]:
                        lgr.critical_raise(
                            f"Null colocalizations for '{null_str}' not found. "
                            f"'{mc_method}' requires the full null distributions. "
                            "Either re-run permute(), or reload the object with save_nulls=True "
                            "(note: correct_p() with 'maxT'/'step_maxT'/'minP'/'step_minP'/'kminP' "
                            "should be called before saving without nulls).",
                            KeyError
                        )
                    null_colocs = self._nulls["_colocs"][null_str]
                    # observed statistics on the same footing as the null (pooled across Y
                    # rows if permute() pooled them), aligned to the uncorrected p-values
                    obs_stats = self._obs_stats_for_null(
                        coloc=coloc, stat=stat, xdimred=xdimred, ytrans=ytrans, xsea=xsea,
                        pooled=pooled, template=p_values,
                    )
                    # get tail (use stored resolved p_tails if available, else default)
                    p_tails_stored = self._nulls.get(f"p_tails_{null_str}", {})
                    tail = p_tails_stored.get(stat, "two")
                    # maxT compares raw statistics across X: warn if their nulls differ in
                    # scale (checked on the data rather than guessed from the settings)
                    if mc_method in {"maxT", "step_maxT"}:
                        ratio, widest, narrowest = _family_scale_ratio(
                            _null_stats_to_array(null_colocs, stat).astype(float), tail, how="r"
                        )
                        if ratio > _MAXT_SCALE_RATIO_WARN:  # False for NaN
                            row_info = (f" in Y row '{p_values.index[widest[0]]}'"
                                        if p_values.shape[0] > 1 else "")
                            if xsea:
                                hint = " This is expected for XSEA with sets of different sizes."
                            elif stat in {"beta", "individual"} and "x" not in (self._zscore or ""):
                                hint = (" X was not z-scored, so regression coefficients don't "
                                        "share a scale; standardize='x' may help.")
                            else:
                                hint = (" For single maps this typically reflects differences in "
                                        "their spatial autocorrelation.")
                            lgr.warning(
                                f"'{mc_method}' compares raw '{stat}' statistics across X "
                                f"columns, but their null distributions differ in width by a "
                                f"factor of {ratio:.1f}{row_info} (widest: "
                                f"'{p_values.columns[widest[1]]}', narrowest: "
                                f"'{p_values.columns[narrowest[1]]}'). The widest-null columns "
                                "then produce nearly every family maximum, leaving the narrowest "
                                "effectively unrejectable (FWER is still controlled, but power "
                                f"is unbalanced).{hint} Use mc_method='minP'/'step_minP' for a "
                                "scale-invariant correction."
                            )
                    n_false = _parse_kminp(mc_method)
                    if n_false is not None:
                        def correction_fn(*args, **kwargs):
                            return kminP_correction(*args, n_false=n_false, **kwargs)
                    else:
                        correction_fn = {
                            "maxT": maxT_correction, "step_maxT": step_maxT_correction,
                            "minP": minP_correction, "step_minP": step_minP_correction,
                        }[mc_method]
                    p_corr[p_str_mc], _ = correction_fn(
                        obs_stats, null_colocs, stat=stat,
                        tail=tail, how="r",
                        alpha=mc_alpha, dtype=self._dtype,
                        p_raw=p_values,
                    )

        else:
            # statsmodels path
            for p_str in p_strs:
                p_str_mc = p_str.replace("mc-none", f"mc-{mc_key}")
                p_corr[p_str_mc], _ = mc_correction(
                    self._p_colocs[p_str],
                    alpha=mc_alpha,
                    method=mc_method,
                    how=how,
                    dtype=self._dtype
                )

        # save and return
        if store:
            for p_str in p_corr:
                self._p_colocs[p_str] = p_corr[p_str]
            self._set_last(mc_method=mc_method)
            return self
        return p_corr

    def _obs_stats_for_null(self, coloc, stat, xdimred, ytrans, xsea, pooled, template):
        """
        Observed statistics on the same footing as a stored permutation null.

        For a null computed with ``pooled_p="mean"``/``"median"`` over several Y
        rows, :meth:`permute` compared the *pooled* observed statistic against a
        null of pooled statistics -- reproduce exactly that reduction (``"rho"``
        pooled on the Fisher-z scale, never raw), instead of the per-row
        colocalizations :meth:`get_colocalizations` returns. The result is
        labeled like `template` (the stored uncorrected p-values of the same
        test), in the same positional order the null was computed in.
        """
        with _quiet():
            obs = self.get_colocalizations(
                method=coloc, stats=[stat],
                X_reduction=xdimred, Y_transform=ytrans,
                xsea=xsea, force_dict=True,
            )[stat]
        vals = np.array(obs, dtype=float)
        if pooled in ("mean", "median") and vals.shape[0] > 1:
            # same Fisher-z-before-pooling rule as permute() (see _rho_already_z there)
            if stat == "rho" and not self._coloc_kwargs_by_method.get(coloc, {}).get("r_to_z", True):
                vals = rho_to_z(vals)
            reducer = np.nanmedian if pooled == "median" else np.nanmean
            vals = reducer(vals, axis=0)[np.newaxis, :]
        if vals.shape != template.shape:
            lgr.critical_raise(
                f"Observed '{stat}' statistics ({vals.shape}) don't match the stored uncorrected "
                f"p-values ({template.shape}) for coloc='{coloc}', pooled_p='{pooled}'.",
                ValueError
            )
        return pd.DataFrame(vals, index=template.index, columns=template.columns)

    # ----------------------------------------------------------------------------------------------

    def normalize_colocalizations(self, coloc_method=None, z_method="robust", store=True,
                                  verbose=None):
        """
        Z-score observed colocalization statistics against their null
        permutation distribution (per X column), producing values that are more
        comparable across colocalization methods/maps with different natural
        scales. This is distinct from any z-scoring of the raw input data
        (``standardize=`` at init) -- it normalizes colocalization *output*
        against the null computed by :meth:`permute`, which must have been run
        first. Also distinct from :meth:`colocalize`'s own ``r_to_z`` (Fisher-z
        transform of ``"rho"``, applied once, upstream, at colocalize()-time):
        if that was active (the default), this function's null-relative
        z-score is computed on the *already* Fisher-z ``"rho"`` values, not
        raw correlations -- a "z-score of a z" for correlation-based methods,
        not a Fisher-z itself.

        Parameters
        ----------
        coloc_method : str, optional
            Restrict normalization to one colocalization method's stored null
            results. Defaults to normalizing all of them.
        z_method : {"robust", "standard"}, default "robust"
            ``"robust"`` uses a median/MAD-based z-score (columns with zero MAD
            become NaN); anything else uses a standard mean/SD-based z-score.
            Remembered as the "last used" ``z_method`` for later calls (e.g.
            :meth:`plot`).
        store : bool, default True
            Store the normalized values on the object (accessible via
            :meth:`get_normalized_colocalizations`).
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        NiSpace
            Returns ``self`` (for chaining), regardless of ``store``.
        """
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)
        lgr.info("*** NiSpace.normalize_colocalizations() - Normalize colocalizations against null "
                 "distribution. ***")
        lgr.info(f"Z-score method: {'robust (median/MAD)' if z_method == 'robust' else 'standard (mean/SD)'}.")

        _pasta_keys = [k for k in self._p_colocs
                       if "mc-none" in k and _parse_df_string(k).get("null") == "pasta"
                       and (coloc_method is None or f"coloc-{coloc_method.lower()}" in k)]
        _null_keys = [k for k in self._nulls["_colocs"]
                      if coloc_method is None or f"coloc-{coloc_method.lower()}" in k]
        if _pasta_keys and not _null_keys:
            lgr.critical_raise(_PASTA_NO_NULLS, _NoNullDistributionError)
        if _pasta_keys:
            lgr.info(f"Skipping {len(_pasta_keys)} PaSTA result(s) (maps_method='pasta'): no "
                     "null distribution to normalize against.")
        if not self._nulls["_colocs"]:
            lgr.critical_raise(
                "No null colocalizations found. "
                "Run permute() first, or reload the object with save_nulls=True "
                "(note: normalize_colocalizations() should be called before saving without nulls).",
                ValueError
            )

        score_fn = rzscore_nan if z_method == "robust" else zscore_nan
        self._set_last(z_method=z_method)

        null_keys = list(self._nulls["_colocs"].keys())
        if coloc_method is not None:
            null_keys = [k for k in null_keys if f"coloc-{coloc_method.lower()}" in k]

        for null_str in null_keys:
            fields  = _parse_df_string(null_str)
            xdimred = _parse_bool(fields.get("xdimred", False))
            ytrans  = _parse_bool(fields.get("ytrans", False))
            coloc   = fields.get("coloc")
            xsea    = _parse_bool(fields.get("xsea", False))
            perm    = fields.get("perm")
            pooled  = _parse_bool(fields.get("pooled", False))

            null_colocs = self._nulls["_colocs"][null_str]
            stats = _get_coloc_stats(coloc, permuted_only=True)

            for stat in stats:
                with _quiet():
                    obs_dict = self.get_colocalizations(
                        method=coloc, stats=[stat],
                        X_reduction=xdimred, Y_transform=ytrans,
                        xsea=xsea, force_dict=True,
                    )
                if stat not in obs_dict:
                    continue
                obs_df = obs_dict[stat]

                null_arr = _null_stats_to_array(null_colocs, stat).astype(float)
                z_arr = score_fn(np.array(obs_df, dtype=float), null_arr)
                z_df = pd.DataFrame(z_arr, index=obs_df.index, columns=obs_df.columns,
                                    dtype=self._dtype)

                if store:
                    z_str = _get_df_string(
                        "z",
                        xdimred=xdimred, ytrans=ytrans,
                        method=coloc, stat=stat,
                        xsea=xsea, perm=perm, null=fields.get("null"), pooled_p=pooled,
                    )
                    self._z_colocs[z_str] = z_df
                    lgr.info(f"Stored normalized colocalizations: {z_str}")

        return self


    # PLOT ====================================================================================

    _CORRELATION_PLOT_METHODS = ("spearman", "pearson")

    def _z_regression(self, method):
        """Z regression behind the `method` colocalizations, as colocalize() resolved it (its
        defaults if `method` was not run yet): dict with regress_x, regress_y (by colocalize()),
        y_cleaned (Z regressed from the stored Y by clean_y()), zy_matched, z_names."""
        clean_y_z = bool(getattr(self, "_clean_y_z", False))
        ckw = self._coloc_kwargs_by_method.get(method)
        if ckw is not None:
            rz, zy_matched = ckw.get("regress_z") or "", bool(ckw.get("zy_matched"))
        else:
            rz, zy_matched = ("xy" if self._Z is not None else ""), False
            if clean_y_z:
                rz = rz.replace("y", "")
        z_names = [] if self._Z is None else \
            [str(i[-1] if isinstance(i, tuple) else i) for i in self._Z.index]
        return dict(regress_x="x" in rz, regress_y="y" in rz, y_cleaned=clean_y_z,
                    zy_matched=zy_matched, z_names=z_names)

    def _z_title_line(self, method):
        """Auto-title line for the Z regression behind `method`, or None."""
        zr = self._z_regression(method)
        return _z_regression_label(zr["regress_x"], zr["regress_y"] or zr["y_cleaned"],
                                   zr["zy_matched"], zr["z_names"])

    def _auto_plot_kind(self, method, stats, X_reduction, Y_transform, xsea, Y_maps, X_maps,
                        values, plot_nulls, permute_what, maps_method, colocalizations_dict,
                        nulls_dict, p_dict, pc_dict, plot_kwargs, nullplot_kwargs):
        """plot(kind="auto"): {stat: (kind, reason)}, or None if there is nothing to decide on.

        Heatmap for several X maps x several distinct Y maps whose p-values (if any) are per
        cell; categorical plot otherwise: one Y or one X map (or one value per Y map, e.g. R²),
        Y rows from a transform (e.g. one map per subject), p-values pooled across Y maps (the
        categorical plot shows the null of the Y mean they were tested against), matched pairs,
        or options that only the categorical plot has."""
        reason = None
        if any(d is not None for d in (colocalizations_dict, nulls_dict, p_dict, pc_dict)):
            reason = "results passed in"
        elif values == "p":
            reason = "values='p'"
        elif plot_nulls is not True or nullplot_kwargs:
            reason = (f"plot_nulls={plot_nulls!r}" if plot_nulls is not True
                      else "null-distribution options set")
        elif plot_kwargs and set(plot_kwargs) - _HEATMAP_PLOT_KEYS:
            reason = "plot_kwargs of the categorical plot"
        self._check_fit()
        method, X_reduction, Y_transform, xsea, perm = self._get_last(
            method=method, X_reduction=X_reduction, Y_transform=Y_transform, xsea=xsea,
            perm=permute_what)
        if method is None:
            return None
        try:
            with _quiet():
                colocs = self.get_colocalizations(method=method, stats=stats,
                                                  X_reduction=X_reduction,
                                                  Y_transform=Y_transform, xsea=xsea,
                                                  force_dict=True)
        except Exception:
            return None                     # the categorical route raises its usual error
        if reason is None and isinstance(perm, str) and perm.lower() == "pairs":
            reason = "matched pairs"
        pooled = None

        out = {}
        for stat, df in colocs.items():
            if reason is not None:
                out[stat] = ("categorical", reason)
                continue
            n_y = df.shape[0] if Y_maps is None else len(_match_maps(df.index, Y_maps))
            n_x = df.shape[1] if X_maps is None else len(_match_maps(df.columns, X_maps))
            if n_y <= 1:
                out[stat] = ("categorical", "one Y map")
            elif n_x <= 1:
                out[stat] = ("categorical", "one value per Y map" if df.shape[1] == 1
                             else "one X map")
            elif Y_transform:
                out[stat] = ("categorical", f"{n_y} Y rows from the transform "
                             f"'{Y_transform}'")
            else:
                if pooled is None:
                    pooled = bool(perm) and bool(self._resolve_pooled_p(
                        None, method, perm, xsea, X_reduction, Y_transform,
                        maps_method=maps_method))
                if pooled:
                    out[stat] = ("categorical", "p-values pooled across Y maps: one null of "
                                 "the Y mean per X map")
                else:
                    out[stat] = ("heatmap", f"{n_x} X x {n_y} Y maps, "
                                 + ("p-values per cell" if perm else "no permutation"))
        return out or None

    def _heatmap_z(self, get_kwargs, permute_what):
        """Null-normalized colocalizations for the heatmap sizes: the stored ones, else computed
        with normalize_colocalizations() (same formula). None without a null distribution."""
        kw = dict(get_kwargs, force_dict=True, perm=permute_what)
        try:
            with _quiet():
                return self.get_normalized_colocalizations(**kw)
        except _NoNullDistributionError:
            return None
        except KeyError:
            pass
        try:
            with _quiet():
                self.normalize_colocalizations(
                    coloc_method=kw["method"],
                    z_method=self._last_settings.get("z_method", "robust"))
                return self.get_normalized_colocalizations(**kw)
        except (_NoNullDistributionError, KeyError, ValueError):
            return None

    def _plot_heatmap(self, method, stats, X_reduction, Y_transform, xsea, Y_maps, X_maps,
                      values, mc_method, annot_p, permute_what, maps_method, title, sort_by,
                      n_categories, colocalizations_dict, p_dict, pc_dict, fig, ax, figsize,
                      show, plot_kwargs):
        """plot(kind="heatmap"): X maps x Y maps, one figure per statistic."""
        plot_kwargs = {} if plot_kwargs is None else dict(plot_kwargs)
        if values not in ("coloc", "z"):
            lgr.critical_raise(f"plot(kind='heatmap') shows values='coloc' or 'z', got "
                               f"{values!r}; significance is shown by ☆/★ in the cells.",
                               ValueError)
        if fig is not None and ax is None:
            lgr.critical_raise("Pass ax= (with or without fig=) to draw the heatmap into an "
                               "existing figure.", ValueError)
        self._check_fit()
        method, X_reduction, Y_transform, xsea, permute_what = self._get_last(
            method=method, X_reduction=X_reduction, Y_transform=Y_transform, xsea=xsea,
            perm=permute_what)
        if colocalizations_dict is None and method is None:
            lgr.critical_raise("Provide either a method name or a colocalization result!",
                               ValueError)
        internal = colocalizations_dict is None
        if internal and permute_what:
            permute_what = self._resolve_permute_what(
                permute_what, method, xsea, X_reduction, Y_transform,
                self._resolve_pooled_p(None, method, permute_what, xsea, X_reduction,
                                       Y_transform, maps_method=maps_method))
        get_kwargs = dict(method=method, stats=stats, X_reduction=X_reduction,
                          Y_transform=Y_transform, xsea=xsea, maps_method=maps_method)
        rho_is_z = internal and (
            bool(xsea) or self._coloc_kwargs_by_method.get(method, {}).get("r_to_z", True))
        set_sizes = (_set_size_labels(self._X)
                     if xsea and internal and not X_reduction else None)

        # results: colocalizations, Z against the nulls, p-values. Pooled p-values (several Y
        # rows, pooled_p="mean"/"median") test each X map: the stored null is that of the Y
        # mean, so there is no null per cell -> no |Z| sizes; the X labels carry the pooled
        # significance instead.
        z_dict = None
        pooled = False
        if internal:
            self._check_colocalize(method=method, stats=stats, xdimred=X_reduction,
                                   ytrans=Y_transform, xsea=xsea)
            if permute_what:
                pooled = bool(self._resolve_pooled_p(None, method, permute_what, xsea,
                                                     X_reduction, Y_transform,
                                                     maps_method=maps_method))
            with _quiet():
                colocalizations_dict = self.get_colocalizations(**get_kwargs, force_dict=True)
            if permute_what and not pooled:
                z_dict = self._heatmap_z(get_kwargs, permute_what)
        elif not isinstance(colocalizations_dict, dict):
            lgr.critical_raise("Provide colocalizations as dict as returned by "
                               "NiSpace.get_colocalizations(force_dict=True)!", TypeError)
        if values == "z":
            if z_dict is None:
                lgr.critical_raise(
                    "values='z' needs one null distribution per cell: permute() with map or "
                    "group nulls and pooled_p=False (PaSTA has none)." if not pooled else
                    "values='z' needs one null distribution per cell, but the p-values were "
                    "pooled across Y maps. Run permute(..., pooled_p=False).", ValueError)
            colocalizations_dict = {s: z_dict[s] for s in colocalizations_dict if s in z_dict}

        _mc = mc_method or self._last_settings.get("mc_method")
        _mc_label = _get_correct_mc_method(_mc) if _mc else None     # e.g. "fdr_bh"
        if _mc:
            _mc = _mc_label.replace("_", "").replace("-", "")
        if internal and annot_p is not False and permute_what:
            for name, mc in (("p", None), ("pc", _mc)):
                if (p_dict if name == "p" else pc_dict) is not None or (name == "pc" and not mc):
                    continue
                try:
                    with _quiet():
                        got = self.get_p_values(**get_kwargs, permute_what=permute_what,
                                                mc_method=mc, force_dict=True)
                except Exception:
                    got = None
                if name == "p":
                    p_dict = got or None
                else:
                    pc_dict = got or None

        # Y / X selection (all tables alike)
        ref = next(iter(colocalizations_dict.values()))
        keep_y = None if Y_maps is None else _match_maps(ref.index, Y_maps)
        keep_x = None if X_maps is None else _match_maps(ref.columns, X_maps)
        if keep_y is not None and not keep_y:
            lgr.critical_raise(f"No Y maps matching {Y_maps!r} found.", ValueError)
        if keep_x is not None and not keep_x:
            lgr.critical_raise(f"No X maps matching {X_maps!r} found.", ValueError)

        def _sel(df, rows=True):
            if keep_y is not None and rows and df.shape[0] == ref.shape[0]:
                df = df.iloc[keep_y]
            if keep_x is not None:
                df = df.iloc[:, keep_x]
            return df

        out = {}
        for stat in [s for s in colocalizations_dict if s != "intercept"]:
            colocs = _sel(colocalizations_dict[stat])
            p_df = _sel(p_dict[stat]) if p_dict and stat in p_dict else None
            pc_df = _sel(pc_dict[stat]) if pc_dict and stat in pc_dict else None
            z_df = _sel(z_dict[stat]) if (z_dict and stat in z_dict and values == "coloc") \
                else None

            # X order (sort_by) and number (n_categories), as in the categorical plot
            order = np.arange(colocs.shape[1])
            if sort_by is not None:
                src = {"coloc": colocs, "abs_coloc": colocs.abs(), "z": z_df,
                       "abs_z": None if z_df is None else z_df.abs(), "p": p_df}
                if sort_by not in src:
                    lgr.critical_raise(f"sort_by must be one of {sorted(src)}, got "
                                       f"{sort_by!r}.", ValueError)
                if src[sort_by] is None:
                    lgr.critical_raise(f"sort_by={sort_by!r} needs "
                                       f"{'p-values' if sort_by == 'p' else 'null distributions'}.",
                                       ValueError)
                key = np.asarray(src[sort_by].mean(axis=0), float)
                order = np.argsort(key if sort_by == "p" else -key, kind="stable")
            if n_categories is not None and colocs.shape[1] > n_categories:
                if sort_by is None:
                    lgr.warning(f"Plot skipped: {colocs.shape[1]} X maps exceed n_categories="
                                f"{n_categories}. To show the top {n_categories}, add "
                                "sort_by='abs_z'. To show all, pass n_categories=None.")
                    continue
                order = order[:n_categories]
                lgr.info(f"Showing top {n_categories} of {colocs.shape[1]} X maps (sorted by "
                         f"'{sort_by}').")
            if not np.array_equal(order, np.arange(colocs.shape[1])):
                colocs = colocs.iloc[:, order]
                p_df = None if p_df is None else p_df.iloc[:, order]
                pc_df = None if pc_df is None else pc_df.iloc[:, order]
                z_df = None if z_df is None else z_df.iloc[:, order]

            if title == "auto":
                _title = f"{nice_stats_labels(method)} colocalization"
                if Y_transform:
                    _title += f"\nafter {nice_stats_labels(Y_transform.replace('(a,b)', ''))} transform"
                _z_line = self._z_title_line(method) if internal else None
                if _z_line:
                    _title += f"\n{_z_line}"
                if permute_what:
                    _title += f"\n(permutation of {nice_stats_labels(permute_what)})"
            else:
                _title = title
            lgr.info(f"Creating heatmap for method {method}, colocalization stat {stat}.")
            if z_df is None and values == "coloc" and p_df is not None \
                    and p_df.shape[0] == colocs.shape[0]:
                lgr.info("No null distribution (e.g. PaSTA): cell size shows the significance "
                         "tier instead of |Z|.")
            out[stat] = _plot_heatmap(
                colocs, stat, method, p_df=p_df, pc_df=pc_df, z_df=z_df,
                values=values, mc_method=_mc_label, annot_p=annot_p, title=_title, ax=ax,
                figsize=figsize, kwargs=plot_kwargs, rho_is_z=rho_is_z, set_sizes=set_sizes,
                xsea=bool(xsea))
            if show:
                plt.show()
        if not out:
            return None
        return out[next(iter(out))] if len(out) == 1 else out

    def _plot_correlation(self, method, X_reduction, Y_transform, Y_maps, X_maps, permute_what,
                          mc_method, annot_p, title, fig, ax, figsize, show, plot_kwargs,
                          maps_method=None):
        """plot(kind="correlation"): parcel-wise scatter of one Y row vs. selected X maps, or one
        regression line per Y row if several are selected."""
        from scipy.stats import rankdata
        plot_kwargs = {} if plot_kwargs is None else dict(plot_kwargs)
        self._check_fit()

        # method: explicit, else the last pairwise method, else spearman
        if method is None:
            last = self._last_settings.get("method")
            method = last if last in self._CORRELATION_PLOT_METHODS else "spearman"
        if method not in self._CORRELATION_PLOT_METHODS:
            lgr.critical_raise(
                f"plot(kind='correlation') shows pairwise correlations; method must be one of "
                f"{self._CORRELATION_PLOT_METHODS}, got '{method}'.", ValueError)
        _, X_reduction, Y_transform, _, permute_what = self._get_last(
            method=method, X_reduction=X_reduction, Y_transform=Y_transform, xsea=None,
            perm=permute_what)
        spearman = "spearman" in method
        # Z regression as in the stored colocalizations: residuals on the regressed side(s)
        zr = self._z_regression(method)
        reg_x, reg_y = zr["regress_x"], zr["regress_y"]

        with _quiet():
            X = self.get_x(X_reduction=X_reduction)
            Y = self.get_y(Y_transform=Y_transform)

        # one Y row (scatter) or several (one regression line each), up to max_panels X maps
        if isinstance(Y_maps, str) and Y_maps.lower() == "all":
            y_pos = list(range(len(Y)))
        elif Y_maps is not None:
            queries = [Y_maps] if isinstance(Y_maps, (str, int)) else list(Y_maps)
            y_pos = list(dict.fromkeys(i for q in queries for i in _match_maps(Y.index, q)))
        else:
            y_pos = list(range(len(Y)))
        if not y_pos or (Y_maps is None and len(y_pos) > 1):
            lgr.critical_raise(
                f"plot(kind='correlation'): {len(y_pos)} Y rows match. Select one with Y_maps= "
                f"for a scatter plot, or several (a list, or Y_maps='all') for one regression "
                f"line per row (available: {[str(i) for i in Y.index[:10]]}"
                f"{' ...' if len(Y) > 10 else ''}).", ValueError)
        lines = len(y_pos) > 1
        if X_maps is None:
            x_pos = list(range(len(X)))
        else:  # panels in the order the maps were asked for
            queries = [X_maps] if isinstance(X_maps, (str, int)) else list(X_maps)
            x_pos = list(dict.fromkeys(i for q in queries for i in _match_maps(X.index, q)))
        if not x_pos:
            lgr.critical_raise(f"No X maps matching {X_maps!r} found.", ValueError)
        max_panels = plot_kwargs.pop("max_panels", 12)
        if max_panels is not None and len(x_pos) > max_panels:
            lgr.critical_raise(
                f"{len(x_pos)} X maps selected; plot(kind='correlation') draws one panel per map "
                f"(max_panels={max_panels}). Select maps with X_maps=.", ValueError)
        y_row = Y.iloc[y_pos[0]]
        X_sel = X.iloc[x_pos]
        Y_arr = np.asarray(Y.iloc[y_pos], dtype=float)
        X_arr = np.asarray(X_sel, dtype=float)

        Z_arr = np.asarray(self._Z, dtype=float) if (reg_x or reg_y) else None

        def _rank(v, keep):
            out = np.full(v.shape, np.nan)
            out[keep] = rankdata(v[keep])
            return out

        def _resid(v, Zm, keep):
            D = np.column_stack([np.ones(keep.sum()), Zm[:, keep].T])
            beta = np.linalg.lstsq(D, v[keep], rcond=None)[0]
            out = np.full(v.shape, np.nan)
            out[keep] = v[keep] - D @ beta
            return out

        # plotted values: the data as they are (default), ranks (`ranks`), or residuals (sides
        # with Z regressed); `standardize` z-scores each row's plotted values, so a fitted line's
        # slope is the correlation of what is shown
        ranks = bool(plot_kwargs.pop("ranks", False))
        standardize = bool(plot_kwargs.pop("standardize", False))

        def _z(v, keep):
            out = np.full(v.shape, np.nan)
            sd = v[keep].std()
            out[keep] = (v[keep] - v[keep].mean()) / (sd if sd > 0 else 1.0)
            return out

        def _pair(xv, yv, Z):
            keep = np.isfinite(xv) & np.isfinite(yv)
            if Z is not None:
                keep &= np.isfinite(Z).all(axis=0)
            xr, yr = (_rank(xv, keep), _rank(yv, keep)) if spearman else (xv, yv)
            if Z is not None:
                Zr = np.vstack([_rank(z, keep) for z in Z]) if spearman else Z
                if reg_x:
                    xr = _resid(xr, Zr, keep)
                if reg_y:
                    yr = _resid(yr, Zr, keep)
            r = np.corrcoef(xr[keep], yr[keep])[0, 1]
            # shown: residuals where regressed, else ranks (`ranks`) or the data as they are
            xd = xr if reg_x else ((xr if spearman else _rank(xv, keep)) if ranks else xv)
            yd = yr if reg_y else ((yr if spearman else _rank(yv, keep)) if ranks else yv)
            if standardize:
                xd, yd = _z(xd, keep), _z(yd, keep)
            return r, np.where(keep, xd, np.nan), np.where(keep, yd, np.nan)

        def _z_for(i_y):
            # Z for one Y row: all Z maps, or the row's own Z map with zy_matched
            if Z_arr is None:
                return None
            if zr["zy_matched"]:
                if len(Z_arr) != len(Y):
                    lgr.critical_raise(
                        f"zy_matched: {len(Z_arr)} Z maps but {len(Y)} Y rows.", ValueError)
                return Z_arr[i_y:i_y + 1]
            return Z_arr

        # (n_x, n_y) correlations and (n_x, n_y, n_parcels) plotted values
        pairs = [[_pair(xv, yv, _z_for(i_y)) for i_y, yv in zip(y_pos, Y_arr)] for xv in X_arr]
        rs = np.array([[p[0] for p in row] for row in pairs])
        xs = np.array([[p[1] for p in row] for row in pairs])
        ys = np.array([[p[2] for p in row] for row in pairs])

        # stored permutation p-values (corrected if a correction was run)
        # stored permutation p-values: uncorrected, plus the correction if one was run; labels as
        # in the categorical plot's legend (the mc_method string as given)
        p_annot = []
        if annot_p and permute_what and not lines:
            mc = mc_method or self._last_settings.get("mc_method")
            if isinstance(mc, str) and mc.lower() in ("uncorrected", "none", "false"):
                mc = None
            # pairwise plot of single maps: always the non-XSEA results
            _perm = self._resolve_permute_what(
                permute_what, method, False, X_reduction, Y_transform,
                self._resolve_pooled_p(None, method, permute_what, False, X_reduction,
                                       Y_transform, maps_method=maps_method))
            _wanted = [(None, _p_label())]
            if mc:
                _mc_lab = mc_method or _get_correct_mc_method(mc)   # label form, e.g. "fdr_bh"
                _wanted.append((_get_correct_mc_method(mc).replace("_", "").replace("-", ""),
                                _p_label(_mc_lab)))
            for _mc, _lab in _wanted:
                try:
                    with _quiet():
                        p_df = self.get_p_values(method=method, X_reduction=X_reduction,
                                                 Y_transform=Y_transform, permute_what=_perm,
                                                 xsea=False, mc_method=_mc,
                                                 maps_method=maps_method)
                    p_df = next(iter(p_df.values())) if isinstance(p_df, dict) else p_df
                    p_annot.append((_lab, np.asarray(p_df.iloc[y_pos[0], x_pos], dtype=float)))
                except Exception as e:  # no p-values for this setting: plot without
                    lgr.info(f"No p-values ({_lab}) to annotate: {e}")

        # point colours: compartment for combined parcellations
        color_by = plot_kwargs.pop("color_by", "auto")
        groups = None
        if color_by == "auto":
            color_by = "compartment" if getattr(self._parc, "_is_combined", False) else None
        if color_by == "compartment":
            if not getattr(self._parc, "_is_combined", False):
                lgr.warning("color_by='compartment' needs a combined cortex+subcortex "
                            "parcellation; ignoring.")
            else:
                sc_labels = {str(self._parc._labels[i]) for i in self._parc.get_sc_idc()}
                groups = np.array(["Subcortex" if str(c) in sc_labels else "Cortex"
                                   for c in X.columns])
        elif color_by is not None:
            lgr.critical_raise(f"color_by must be 'compartment' or None, got {color_by!r}.",
                               ValueError)

        def _what(regressed):
            w = "residual" if regressed else ("rank" if ranks else None)
            if standardize:
                w = f"z-scored {w}" if w else "z-scored"
            return w
        # Y counts as residual also when clean_y() regressed Z from it
        x_what, y_what = _what(reg_x), _what(reg_y or zr["y_cleaned"])
        if lines:
            y_name = "Y"
        else:
            y_name = str(y_row.name[-1] if isinstance(y_row.name, tuple) else y_row.name)
        if Y_transform:
            y_name = nice_stats_labels(Y_transform.split("(")[0])
        y_axis_label = f"{y_name}" + (f" ({y_what})" if y_what else "")
        x_labels = _clean_map_labels(X_sel.index)
        if title == "auto":
            title = None if len(x_pos) == 1 else f"{nice_stats_labels(method)} colocalization"
            _z_line = self._z_title_line(method)
            if title and _z_line:
                title += f"\n{_z_line}"
        # partial: Z regressed from both sides, semi-partial: from one
        n_regressed = int(reg_x) + int(reg_y or zr["y_cleaned"])
        stat_label = {"spearman": r"$\rho$", "pearson": "$r$"}[method]
        if n_regressed:
            stat_label = ("partial " if n_regressed == 2 else "semi-partial ") + stat_label

        if lines:
            # line colours: groups= (one label per selected or per Y row), else the groups of
            # transform_y(), matched by row label (raw Y with Y_transform=False, or subject-wise
            # transforms keeping a subset of subjects, e.g. zscore(a,b) -> group a only)
            y_groups = plot_kwargs.pop("groups", None)
            # line labels: "maps" = own colour + legend entry per Y row (default for up to
            # _LINE_LABEL_MAX_MAPS rows without explicit groups), "groups" = colour by group
            line_labels = plot_kwargs.pop("line_labels", "auto")
            if line_labels not in ("auto", "maps", "groups"):
                lgr.critical_raise(f"line_labels must be 'auto', 'maps' or 'groups', got "
                                   f"{line_labels!r}.", ValueError)
            if line_labels == "auto":
                line_labels = ("maps" if y_groups is None and len(y_pos) <= _LINE_LABEL_MAX_MAPS
                               else "groups")
            row_labels = None
            if line_labels == "maps":
                # readable labels as in the heatmap ("dx-mdd_age-adult_..." -> "MDD (adult)");
                # a palette dict keyed by the original labels still applies
                raw = [str(i[-1] if isinstance(i, tuple) else i) for i in Y.index[y_pos]]
                row_labels = _clean_map_labels(raw)
                if isinstance(plot_kwargs.get("palette"), dict):
                    pal = plot_kwargs["palette"]
                    plot_kwargs["palette"] = {**{c: pal[r] for r, c in zip(raw, row_labels)
                                                 if r in pal}, **pal}
                y_groups = None
            stored = getattr(self, "_groups", None)
            if row_labels is not None:
                pass
            elif y_groups is None and stored is not None and len(stored) == len(self._Y):
                lookup = pd.Series(np.asarray(stored, dtype=object), index=self._Y.index)
                sel_idx = Y.index[y_pos]
                if lookup.index.is_unique and sel_idx.isin(lookup.index).all():
                    y_groups = lookup.loc[sel_idx].to_numpy()
                elif len(Y) == len(self._Y):
                    y_groups = lookup.to_numpy()[y_pos]
            elif y_groups is not None:
                y_groups = np.asarray(y_groups, dtype=object)
                if len(y_groups) == len(Y) and len(Y) != len(y_pos):
                    y_groups = y_groups[y_pos]
                elif len(y_groups) != len(y_pos):
                    lgr.critical_raise(
                        f"groups has {len(y_groups)} labels; expected one per selected Y row "
                        f"({len(y_pos)}) or per Y row ({len(Y)}).", ValueError)
            if y_groups is not None:
                y_groups = np.array(["n/a" if pd.isna(g) else g for g in y_groups], dtype=object)
            plot_kwargs.pop("line", None)  # lines are the plot here
            fig_axes = _plot_correlation_lines(
                x_vals=xs, y_vals=ys, r_values=rs, x_labels=x_labels, stat_label=stat_label,
                groups=y_groups, row_labels=row_labels,
                x_axis_label=(f"X map ({x_what})" if x_what and len(x_pos) > 1 else
                              (f"{x_labels[0]} ({x_what})" if x_what else None)),
                y_axis_label=y_axis_label, title=title, fig=fig, ax=ax, figsize=figsize,
                ncols=plot_kwargs.pop("ncols", None), points=plot_kwargs.pop("points", False),
                mean_line=plot_kwargs.pop("mean_line", True), standardized=standardize,
                kwargs=plot_kwargs)
            if show:
                plt.show()
            return fig_axes

        fig_axes = _plot_correlation(
            x_vals=xs[:, 0], y_vals=ys[:, 0], x_labels=x_labels, y_label=y_name,
            r_values=rs[:, 0], stat_label=stat_label, p_values=p_annot,
            groups=groups,
            x_axis_label=(f"X map ({x_what})" if x_what and len(x_pos) > 1 else
                          (f"{x_labels[0]} ({x_what})" if x_what else None)),
            y_axis_label=y_axis_label, title=title, fig=fig, ax=ax, figsize=figsize,
            ncols=plot_kwargs.pop("ncols", None), line=plot_kwargs.pop("line", True),
            kwargs=plot_kwargs)
        if show:
            plt.show()
        return fig_axes

    def plot(self, kind="auto",
             method=None, stats=None,
             X_reduction=None, Y_transform=None,
             xsea=None,
             Y_maps=None, X_maps=None,
             values="coloc", mc_method=None,
             plot_nulls=True, annot_p=True, permute_what=None, maps_method=None,
             title="auto",
             sort_by=None,        # None | 'coloc'|'abs_coloc'|'z'|'abs_z'|'p' — also enables truncation when n_categories is exceeded
             n_categories=50,     # max categories shown; exceeded + sort_by set → truncate top N; exceeded + no sort_by → skip with warning; None = no limit

             colocalizations_dict=None, nulls_dict=None, p_dict=None, pc_dict=None,
             fig=None, ax=None, figsize=None, show=True,
             plot_kwargs=None, nullplot_kwargs=None,
             verbose=None):
        """
        Plot a stored colocalization result as a categorical (per-X-map) plot,
        one figure per requested statistic, optionally overlaid with the null
        permutation distribution and significance annotation -- or, with
        ``kind="correlation"``, as parcel-wise scatter plots of one Y row against X maps
        (or one regression line per Y row for several rows).

        ``"polar"``, ``"nullhist"`` and ``"annotated"`` are planned for NiSpace 0.2.0
        (`#95 <https://github.com/LeonDLotter/NiSpace/issues/95>`_; passing them raises
        ``NotImplementedError``). Brain maps are plotted with :meth:`plot_brain`.

        Parameters
        ----------
        kind : {"auto", "categorical", "heatmap", "correlation"}, default "auto"
            ``"auto"`` chooses per statistic and logs the choice: ``"heatmap"`` for several X
            maps x several distinct Y maps whose p-values, if any, are per cell
            (:meth:`permute` with ``pooled_p=False``, or no permutation); ``"categorical"``
            otherwise, i.e. for one Y map or one X map (or one value per Y map, e.g. R²), Y
            rows from a :meth:`transform_y` formula (e.g. one map per subject), p-values
            pooled across Y maps (the default for several Y maps: the categorical plot shows
            the null of the Y mean that was tested), matched pairs (``permute_what="pairs"``),
            results passed in as ``*_dict``, ``values="p"``, null-distribution options
            (``plot_nulls=False``, ``nullplot_kwargs``), or ``plot_kwargs`` keys that only the
            categorical plot accepts. Never chooses ``"correlation"``.
            ``"categorical"``: one point/bar per X map (all stats of ``method``).
            ``"heatmap"``: X maps on rows, Y maps on columns, one figure per statistic (see
            :func:`nispace.plotting.heatmap`). Colour = the colocalization (``"rho"`` shown as
            the correlation, i.e. back-transformed with tanh when stored Fisher-z) or, with
            ``values="z"``, the null-normalized Z. With one null distribution per cell
            (:meth:`permute` with ``pooled_p=False``), the marker size is ``abs(Z)`` of the
            cell against its own null and ☆/★ mark uncorrected/corrected ``p < 0.05``, as in
            the categorical plot. Pooled p-values (``pooled_p="mean"``, the default for
            several Y maps) test each X map against the null of the Y mean: then the cells
            show only the colour and the X labels carry ☆/★. Without a null distribution
            (PaSTA) the size shows the significance tier. ``plot_kwargs`` options:
            ``encoding`` ("auto", "z", "tiers", None), ``transpose`` (Y maps on rows),
            ``cmap``, ``vmin``, ``vmax``, ``center``, ``cell`` (inches per cell),
            ``colorbar_label``, ``mask``, ``xlabel_rotation``, ``fontsize``,
            ``colorbar_kwargs``, ``symbol_kwargs``, ``group_kwargs``. ``plot_nulls`` and
            ``nullplot_kwargs`` (null distributions per X map) apply only to
            ``"categorical"`` and raise ``TypeError`` here; ``values="p"`` raises
            ``ValueError``.
            ``"correlation"``: scatter of the parcel values of one Y row (select with
            ``Y_maps`` if there are several) against each selected X map, one panel per X map,
            with a regression line and the correlation (computed from the plotted data) plus
            the stored permutation p-value (if any) in the corner. Only for the pairwise
            methods ``spearman`` and ``pearson`` (default: the last of these used, else
            ``"spearman"``). If :meth:`colocalize` regressed Z from X and/or Y, those sides
            are plotted as residuals (ranked first for Spearman) and labelled "residual"; the
            correlation is labelled "partial" (Z regressed from both sides, including Y
            regressed by :meth:`clean_y`) or "semi-partial" (one side). Combined
            cortex+subcortex parcellations colour points by compartment. The parameters of
            the categorical plot (``stats``, ``xsea``, ``values``, ``plot_nulls``,
            ``sort_by``, ``n_categories``, the ``*_dict`` inputs, ``nullplot_kwargs``) do
            not apply here; setting one raises ``TypeError``.

            Selecting several Y rows (``Y_maps="all"`` or a list) draws one regression line
            per row instead, with a mean line and the mean correlation (Fisher-z averaged) in
            the corner; no p-values. Up to 20 rows, each line gets its own colour and its Y
            map label in the legend (e.g. ENIGMA maps, or the subjects of ``zscore(a,b)``);
            beyond that, or with ``groups``, lines are coloured by group with a mean line per
            group. This shows how consistent an association is
            across the maps that were colocalized one by one, typically the per-subject maps
            of a group comparison: deviation maps of each subject from a reference group
            (``zscore(a,b)``, ``rzscore(a,b)``, ``centile(a,b)``; one map per group-``a``
            subject) or within-subject difference maps (``elemdiff(a,b)`` with
            ``subjects``). Group colours come from :meth:`transform_y` (matched by row label)
            or from labels passed as ``groups``. A group-level map (``cohen(a,b)``, ``hedges(a,b)``,
            ``pairedcohen(a,b)``) is a single row: use the scatter plot.

            By default, the data are plotted as they are (as fitted, transformed, or residuals
            of the Z regression), so offsets and scales stay visible, e.g. each subject's mean
            deviation for ``zscore(a,b)``. ``plot_kwargs`` options: ``ranks`` (bool, default
            False; plot ranks of the sides without Z regression), ``standardize`` (bool, default
            False; z-score each row's plotted values, so a line's slope is the correlation of
            what is shown), ``color_by`` (``"compartment"`` or None; one Y row), ``max_panels``
            (default 12), ``ncols``, ``line`` (default True; one Y row), ``scatter_kws``,
            ``line_kws``, ``sharey``, ``box_aspect`` (height/width of each panel's plot box;
            default 1, i.e. square; None: free), ``fontsize`` (base font size; title, labels
            and legend as in the categorical plot and heatmap). Several Y rows only: ``line_labels`` (``"auto"``;
            ``"maps"``: one colour and legend entry per row; ``"groups"``), ``groups`` (labels
            per selected or per Y row; default: the :meth:`transform_y` groups if they
            match), ``points``
            (default False), ``mean_line`` (default True), ``mean_line_kws``, ``palette``
            (dict or list of colours). Unknown or mode-inapplicable keys raise ``TypeError``.
        method, X_reduction, Y_transform, xsea : optional
            Identify which stored :meth:`colocalize` result to plot; see
            :meth:`colocalize`. Default to the last-used values. Ignored if
            ``colocalizations_dict`` is given directly. In XSEA plots, each set label
            shows the set size: ``(n=k)`` for k maps, or ``(n=k/t)`` for PET maps from
            t molecular targets.
        stats : str or list of str, optional
            Which statistic(s) to plot, one figure each. Defaults to all stats
            found for ``method``.
        Y_maps, X_maps : str or list of str, optional
            Restrict the plot to matching Y/X map labels (exact or substring
            match).
        values : {"coloc", "z", "p"}, default "coloc"
            What to plot: the raw observed statistic (via
            :meth:`get_colocalizations`), the null-normalized z-score (via
            :meth:`get_normalized_colocalizations`, requires
            :meth:`normalize_colocalizations` to have been run), or
            ``-log10(p)`` (via :meth:`get_p_values`; disables ``plot_nulls``
            unconditionally, since null distributions aren't meaningful in
            p-value space).
        mc_method : str, optional
            Which p-value correction to use for annotation/``values="p"``.
            Special values ``"uncorrected"``/``"none"``/``"false"`` force
            uncorrected p-values. Defaults to the last correction used in
            :meth:`correct_p`.
        plot_nulls : bool or {"lines", "bands", "violins"}, default True
            Overlay the null permutation distribution (categorical plot), in one of three
            styles:

            - ``"lines"``: each null value as a thin line across its X map's row, drawn
              without smoothing, so bimodal or skewed nulls stay visible. Values are binned
              on a fixed grid (1000 bins over the null range); a bin with n values draws one
              line as dark as n overlapping lines, so there are never more lines than
              permutations, and few permutations show as few separate lines.
            - ``"bands"``: percentile bands (1/99, 5/95, 25/75) and the median, joined
              across the X maps.
            - ``"violins"``: violin outlines.

            ``True`` uses ``"lines"`` with several X maps and ``"violins"`` with one;
            ``False`` draws no null. With several Y maps, the null shown is that of the Y
            mean (as the mean marker and pooled p-values). Fine-tune a style with
            ``nullplot_kwargs`` (e.g. ``{"lines": {"color": "C0"}}``; see
            :func:`nispace.plotting.nullplot`). Requires ``permute_what`` to be resolvable
            (i.e. :meth:`permute` to have been run); otherwise disabled with a warning.
            Always disabled when ``values="p"``. Other values raise ``ValueError``.
        annot_p : bool or str, default True
            Annotate significance. Also accepts a mode string forwarded to
            ``plotting.print_significance`` (e.g. ``"text"``). Disabled (with a
            warning) under the same condition as ``plot_nulls``.
        permute_what : str, optional
            Which permutation ("what") to pull null distributions/p-values
            from; see :meth:`permute`'s ``what`` argument. Defaults to the
            last-used value. The generic ``"maps"`` resolves as in
            :meth:`get_p_values`. The special value ``"pairs"`` collapses an N x N
            colocalization matrix to its diagonal (matched-pair SPICE-style
            results) before plotting.
        maps_method : str or tuple, optional
            Null method of a map permutation to pull results from; resolves as
            in :meth:`get_p_values`.
        title : str, default "auto"
            Plot title. ``"auto"`` builds one from the method/context (recomputed
            for each statistic when multiple ``stats`` are plotted in one call),
            including a line on any Z regression, e.g. "Z regressed from X and Y (gm, si)"
            (Z names for up to 3 maps, else their number). A custom string is used verbatim
            for every statistic's plot.
        sort_by : {None, "coloc", "abs_coloc", "z", "abs_z", "p"}, optional
            Sort X categories by the mean (or abs mean) observed value,
            z-score, or p-value across Y rows. Also enables truncation (see
            ``n_categories``) when set.
        n_categories : int, optional, default 50
            Maximum number of X categories to display. If exceeded and
            ``sort_by`` is set, truncates to the top N; if exceeded and
            ``sort_by`` is ``None``, that statistic's plot is skipped entirely
            (with a warning) rather than truncating arbitrarily. ``None``
            disables the limit.
        colocalizations_dict : dict, optional
            Pre-computed ``{stat: DataFrame}`` result (as from
            ``get_colocalizations(force_dict=True)``) to plot directly, bypassing
            all internal fetching.
        nulls_dict, p_dict, pc_dict : optional
            Pre-computed null-distribution / uncorrected-p / corrected-p data,
            bypassing the corresponding internal fetch.
        fig, ax : optional
            Existing matplotlib Figure/Axes to draw into (for building custom
            multi-panel figures). Pass both together.
        figsize : tuple, optional
            Figure size; auto-sized by number of X categories if not given.
        show : bool, default True
            Call ``plt.show()`` after each statistic's plot.
        plot_kwargs, nullplot_kwargs : dict, optional
            Extra keyword arguments forwarded to :func:`nispace.plotting.catplot`
            and :func:`nispace.plotting.nullplot` respectively; option dicts update single
            keys of the defaults. The categorical plot shares its layout with the heatmap:
            colorbar right of the axes, then a legend with the sections "Observed", "Null
            distribution" and "Significance"; left-aligned title. Of the legend options, only
            ``{"legend": {"plot": False}}`` (no colorbar and legend; in ``nullplot_kwargs``: no
            null section) and ``{"legend": {"kwargs": {"title": ...}}}`` (colorbar label; null
            section title) apply; others raise ``TypeError``. ``plot_kwargs={"fontsize": ...}``
            sets the base font size (default: the matplotlib font size).
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.

        Returns
        -------
        tuple or dict of tuple
            ``(fig, ax, plot)`` per statistic; a single tuple if only one
            statistic was plotted, otherwise a dict keyed by stat name.
        """
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)

        # plot_nulls: on/off or the style of the null distribution (categorical plot)
        if not (isinstance(plot_nulls, (bool, np.bool_)) or plot_nulls in _NULL_STYLES):
            lgr.critical_raise(
                f"Unknown plot_nulls={plot_nulls!r}; use True (default style), False (no null) "
                f"or one of {list(_NULL_STYLES)}.", ValueError)
        # kind: planned kinds, brain maps, unknown kinds -> error before any work
        _kinds = "'auto', 'categorical', 'heatmap' or 'correlation'"
        if kind in _PLANNED_PLOT_KINDS:
            lgr.critical_raise(
                f"plot(kind='{kind}') is planned for NiSpace 0.2.0 "
                f"(https://github.com/LeonDLotter/NiSpace/issues/95). Available now: {_kinds}.",
                NotImplementedError)
        if kind == "brain":
            lgr.critical_raise(
                "plot() shows colocalization results; brain maps are plotted with "
                "NiSpace.plot_brain() (or nispace.plotting.brainplot). "
                f"Kinds of plot(): {_kinds}.", NotImplementedError)
        if kind not in {"auto", "categorical", "heatmap", "correlation"}:
            lgr.critical_raise(f"Unknown kind {kind!r}; use {_kinds}.", ValueError)

        if kind == "auto":
            args = dict(method=method, stats=stats, X_reduction=X_reduction,
                        Y_transform=Y_transform, xsea=xsea, Y_maps=Y_maps, X_maps=X_maps,
                        values=values, mc_method=mc_method, plot_nulls=plot_nulls,
                        annot_p=annot_p, permute_what=permute_what, maps_method=maps_method,
                        title=title, sort_by=sort_by, n_categories=n_categories,
                        colocalizations_dict=colocalizations_dict, nulls_dict=nulls_dict,
                        p_dict=p_dict, pc_dict=pc_dict, fig=fig, ax=ax, figsize=figsize,
                        show=show, plot_kwargs=plot_kwargs, nullplot_kwargs=nullplot_kwargs,
                        verbose=verbose)
            choice = self._auto_plot_kind(**{k: args[k] for k in (
                "method", "stats", "X_reduction", "Y_transform", "xsea", "Y_maps", "X_maps",
                "values", "plot_nulls", "permute_what", "maps_method", "colocalizations_dict",
                "nulls_dict", "p_dict", "pc_dict", "plot_kwargs", "nullplot_kwargs")})
            if choice is None:        # nothing to decide on (e.g. not colocalized yet)
                return self.plot(kind="categorical", **args)
            groups = {}
            for stat, (k, reason) in choice.items():
                lgr.info(f"plot(kind='auto'): kind='{k}'"
                         + (f" for '{stat}'" if len(choice) > 1 else "") + f" ({reason}).")
                groups.setdefault(k, []).append(stat)
            if len(groups) == 1:
                return self.plot(kind=next(iter(groups)), **args)
            out = {}
            for stat, (k, _) in choice.items():          # mixed kinds: one stat at a time
                res = self.plot(kind=k, **(args | dict(stats=[stat])))
                if res is not None:
                    out[stat] = res
            if not out:
                return None
            return out[next(iter(out))] if len(out) == 1 else out

        lgr.info("*** NiSpace.plot() - Plot colocalization results. ***")

        if kind == "correlation":
            # parameters of the categorical plot (results table per X map: values, sorting,
            # null distributions, sets, results passed in) -> error (not ignored)
            _categorical_only = dict(
                stats=(stats, None), xsea=(xsea, None), values=(values, "coloc"),
                plot_nulls=(plot_nulls, True), sort_by=(sort_by, None),
                n_categories=(n_categories, 50), colocalizations_dict=(colocalizations_dict, None),
                nulls_dict=(nulls_dict, None), p_dict=(p_dict, None), pc_dict=(pc_dict, None),
                nullplot_kwargs=(nullplot_kwargs or None, None),
            )
            _bad = [k for k, (v, d) in _categorical_only.items()
                    if ((v is not None) if d is None else (v != d))]
            if _bad:
                lgr.critical_raise(
                    f"plot(kind='correlation'): {', '.join(repr(k) for k in _bad)} are options "
                    "of the results plots (kind='categorical'/'heatmap'); the correlation plot "
                    "shows the parcel values of the selected maps.", TypeError)
            return self._plot_correlation(
                method=method, X_reduction=X_reduction, Y_transform=Y_transform,
                Y_maps=Y_maps, X_maps=X_maps,
                permute_what=permute_what, mc_method=mc_method, annot_p=annot_p, title=title,
                fig=fig, ax=ax, figsize=figsize, show=show, plot_kwargs=plot_kwargs,
                maps_method=maps_method)
        if kind == "heatmap":
            # options of the categorical plot that have no meaning here -> error (not ignored)
            _categorical_only = dict(plot_nulls=(plot_nulls, True), nulls_dict=(nulls_dict, None),
                                     nullplot_kwargs=(nullplot_kwargs or None, None))
            _bad = [k for k, (v, d) in _categorical_only.items()
                    if ((v is not None) if d is None else (v != d))]
            if _bad:
                lgr.critical_raise(
                    f"plot(kind='heatmap'): {', '.join(repr(k) for k in _bad)} only apply to "
                    "kind='categorical' (null distributions per X map). The heatmap sizes each "
                    "cell by |Z| against its own null.", TypeError)
            return self._plot_heatmap(
                method=method, stats=stats, X_reduction=X_reduction, Y_transform=Y_transform,
                xsea=xsea, Y_maps=Y_maps, X_maps=X_maps, values=values, mc_method=mc_method,
                annot_p=annot_p, permute_what=permute_what, maps_method=maps_method,
                title=title, sort_by=sort_by, n_categories=n_categories,
                colocalizations_dict=colocalizations_dict, p_dict=p_dict, pc_dict=pc_dict,
                fig=fig, ax=ax, figsize=figsize, show=show, plot_kwargs=plot_kwargs)
        # kwargs
        plot_kwargs = {} if plot_kwargs is None else dict(plot_kwargs)
        nullplot_kwargs = {} if nullplot_kwargs is None else dict(nullplot_kwargs)

        # check fit
        self._check_fit()

        # settings
        method, X_reduction, Y_transform, xsea, permute_what = self._get_last(
            method=method,
            X_reduction=X_reduction,
            Y_transform=Y_transform,
            xsea=xsea,
            perm=permute_what
        )

        # check if minimum input provided
        if colocalizations_dict is None and method is None:
            lgr.critical_raise("Provide either a method name or a colocalization result!",
                               ValueError)

        # "maps" shorthand -> stored x/y/xy-maps variant (only when results are pulled internally)
        if colocalizations_dict is None and permute_what:
            permute_what = self._resolve_permute_what(
                permute_what, method, xsea, X_reduction, Y_transform,
                self._resolve_pooled_p(None, method, permute_what, xsea, X_reduction,
                                       Y_transform, maps_method=maps_method))

        # p mode never shows null distributions; z mode supports them
        if values == "p":
            plot_nulls = False

        # check nulls/p plot
        if (plot_nulls or annot_p) and not permute_what:
            lgr.warning("if 'plot_nulls' or 'annot_p', provide 'permute_what' ({'groups', "
                        "'{x|y|xy}maps', 'sets'}). Setting 'plot_nulls' and 'annot_p' to False!")
            plot_nulls = False
            annot_p = False

        # resolve mc_method for p mode
        if values == "p":
            if isinstance(mc_method, str) and mc_method.lower() in ("uncorrected", "none", "false"):
                mc_method = None
            elif mc_method is None:
                mc_method = self._last_settings.get("mc_method")
            if mc_method is not None:
                mc_method = _get_correct_mc_method(mc_method)
            if mc_method:
                lgr.info(f"Plotting −log₁₀(p), corrected: {mc_method}.")
            else:
                lgr.info("Plotting −log₁₀(p), uncorrected.")
        elif values == "z":
            lgr.info("Plotting null-normalised z-scores.")

        # get arguments
        check_kwargs = dict(method=method, stats=stats, xdimred=X_reduction,
                            ytrans=Y_transform, xsea=xsea)
        get_kwargs = dict(method=method, stats=stats, X_reduction=X_reduction,
                          Y_transform=Y_transform, xsea=xsea, maps_method=maps_method)

        # "rho" on the Fisher-z scale? XSEA always pools on it (forced for correlations); else the
        # r_to_z of the stored result. Unknown for a passed-in result -> labelled plain "ρ" / "r".
        _rho_is_z = colocalizations_dict is None and (
            bool(xsea) or self._coloc_kwargs_by_method.get(method, {}).get("r_to_z", True))
        # XSEA: set sizes for the category labels, from the X the sets were built from
        _set_sizes = (_set_size_labels(self._X)
                      if xsea and colocalizations_dict is None and not X_reduction else None)

        # get colocalization results
        _z_method = self._last_settings.get("z_method", "robust")
        if colocalizations_dict is None:
            self._check_colocalize(**check_kwargs)

            if values == "z":
                _z_method = self._last_settings.get("z_method", "robust")
                lgr.info(f"Z-score normalisation method: "
                         f"{'robust (median/MAD)' if _z_method == 'robust' else 'standard (mean/SD)'}.")
                with _quiet():
                    colocalizations_dict = self.get_normalized_colocalizations(
                        **get_kwargs, force_dict=True,
                    )
                if plot_nulls:
                    try:
                        with _quiet():
                            _, nulls_dict = self.get_colocalizations(
                                **get_kwargs, force_dict=True,
                                return_nulls=True, nulls_permute_what=permute_what,
                            )
                    except (KeyError, ValueError):
                        nulls_dict = None
                    if nulls_dict is None:
                        lgr.warning("No nulls found. Not plotting null distributions in z mode.")
                        plot_nulls = False
                else:
                    nulls_dict = None

            elif values == "p":
                _mc = mc_method.replace("_", "").replace("-", "") if mc_method else None
                with _quiet():
                    _p_raw = self.get_p_values(
                        **get_kwargs, permute_what=permute_what, mc_method=_mc,
                        force_dict=True,
                    )
                colocalizations_dict = {
                    stat: df.apply(lambda col: -np.log10(col))
                    for stat, df in _p_raw.items()
                }
                nulls_dict = None

            else:  # values == "coloc"
                with _quiet():
                    colocalizations_dict = self.get_colocalizations(**get_kwargs,
                                                                    force_dict=True)
                nulls_dict = None
                if plot_nulls:
                    try:
                        with _quiet():
                            _, nulls_dict = self.get_colocalizations(
                                **get_kwargs, force_dict=True,
                                return_nulls=True, nulls_permute_what=permute_what,
                            )
                    except (KeyError, ValueError):
                        nulls_dict = None
                if plot_nulls and nulls_dict is None:
                    _null_used = self._last_settings.get("maps_method") if maps_method is None \
                        else _maps_null_label(maps_method)
                    if _null_used == "pasta" and "maps" in str(permute_what):
                        lgr.info("PaSTA has no null distribution; plotting without nulls.")
                    else:
                        lgr.warning("No nulls found. Not plotting null distributions.")
                    plot_nulls = False

        else:
            if not isinstance(colocalizations_dict, dict):
                lgr.critical_raise("Provide colocalizations as dict as returned by "
                                   "NiSpace.get_colocalizations(force_dict=True)!",
                                   TypeError)
            if nulls_dict:
                if not isinstance(nulls_dict, dict):
                    lgr.critical_raise("Provide null colocalizations as dict as returned by "
                                       "NiSpace.get_colocalizations(force_dict=True, "
                                       "return_nulls=True)!", TypeError)
        
        # pairs mode: replace N×N coloc dict with (N, 1) diagonal view for plotting
        if permute_what == "pairs" and colocalizations_dict is not None:
            for stat, coloc_mat in colocalizations_dict.items():
                _diag_vals = np.diag(np.array(coloc_mat))
                colocalizations_dict[stat] = pd.DataFrame(
                    _diag_vals,
                    index=coloc_mat.index,
                    columns=["within_pair"],
                )
            # nulls_dict already has {"within_pair": (1, n_perm)} from get_colocalizations
            # if user passed custom nulls_dict, leave it as-is

        # restrict to given y maps
        keep_y = keep_x = None
        if Y_maps is not None:
            _ref_df = next(iter(colocalizations_dict.values()))
            keep_y = _match_maps(_ref_df.index, Y_maps)
            if not keep_y:
                lgr.critical_raise(f"No Y maps matching {Y_maps!r} found.", ValueError)
            for stat in colocalizations_dict:
                colocalizations_dict[stat] = colocalizations_dict[stat].iloc[keep_y]
                if nulls_dict is not None:
                    if isinstance(nulls_dict[stat], dict):
                        for null_str in nulls_dict[stat]:
                            nulls_dict[stat][null_str] = nulls_dict[stat][null_str].iloc[keep_y]
                    else:
                        nulls_dict[stat] = nulls_dict[stat].iloc[keep_y]

        # restrict to given x maps
        if X_maps is not None:
            _ref_df = next(iter(colocalizations_dict.values()))
            keep_x = _match_maps(_ref_df.columns, X_maps)
            if not keep_x:
                lgr.critical_raise(f"No X maps matching {X_maps!r} found.", ValueError)
            for stat in colocalizations_dict:
                colocalizations_dict[stat] = colocalizations_dict[stat].iloc[:, keep_x]
                if nulls_dict is not None:
                    if isinstance(nulls_dict[stat], dict):
                        nulls_dict[stat] = {
                            k: v for k, v in nulls_dict[stat].items()
                            if k in colocalizations_dict[stat].columns
                        }

        def _filter_dict(d):
            if d is None:
                return None
            out = {}
            for stat, df in d.items():
                if keep_y is not None:
                    df = df.iloc[keep_y]
                if keep_x is not None:
                    df = df.iloc[:, keep_x]
                out[stat] = df
            return out
        # p_dict / pc_dict are always {stat: DataFrame} — plain iloc is fine

        # auto-fetch p-values for annotation (and sort_by="p")
        # resolve effective mc_method: explicit arg > last stored setting
        _annot_mc = mc_method or self._last_settings.get("mc_method")
        if _annot_mc:
            _annot_mc = _get_correct_mc_method(_annot_mc).replace("_", "").replace("-", "")
        if annot_p is not False and values not in ("p",):
            if p_dict is None:
                try:
                    with _quiet():
                        _fetched = self.get_p_values(
                            **get_kwargs, permute_what=permute_what,
                            mc_method=None, force_dict=True,
                        )
                    if _fetched:
                        p_dict = _fetched
                except Exception:
                    pass
            if pc_dict is None and _annot_mc is not None:
                try:
                    with _quiet():
                        _fetched = self.get_p_values(
                            **get_kwargs, permute_what=permute_what,
                            mc_method=_annot_mc, force_dict=True,
                        )
                    if _fetched:
                        pc_dict = _fetched
                except Exception:
                    pass
        p_dict  = _filter_dict(p_dict)
        pc_dict = _filter_dict(pc_dict)

        # loop over stats
        stats = [s for s in colocalizations_dict if s not in ["intercept"]]
        out = {}
        for stat in stats:

            lgr.info(f"Creating {kind} plot for method {method}, colocalization stat {stat}.")
            if title == "auto":
                _title = f"{nice_stats_labels(method)} colocalization"
                if Y_transform:
                    # one part per line: keeps the title narrower than the plot, so it can't run
                    # into the legend column right of it
                    _title += f"\nafter {nice_stats_labels(Y_transform.replace('(a,b)', ''))} transform"
                _z_line = self._z_title_line(method)
                if _z_line:
                    _title += f"\n{_z_line}"
                if permute_what:
                    _perm_str = nice_stats_labels(permute_what)
                    if values == "z":
                        _title += f"\n(permutation of {_perm_str} | normalized)"
                    elif values == "p":
                        _title += f"\n(permutation of {_perm_str} | {_p_label(mc_method)})"
                    else:
                        _title += f"\n(permutation of {_perm_str})"
            else:
                _title = title

            # compute column sort order (positional indices) for sort_by
            _valid_sort_by = {"coloc", "z", "p", "abs_coloc", "abs_z"}
            _sort_order = None
            if sort_by is not None and sort_by not in _valid_sort_by:
                lgr.warning(f"sort_by='{sort_by}' is not a valid option "
                            f"({', '.join(sorted(_valid_sort_by))}). Ignoring.")
                sort_by = None
            if sort_by is not None and colocalizations_dict[stat].shape[1] > 1:
                try:
                    if sort_by in ("coloc", "abs_coloc"):
                        _src = colocalizations_dict[stat]
                        sv = _src.mean(axis=0).abs() if sort_by == "abs_coloc" else _src.mean(axis=0)
                        _ascending = False
                    elif sort_by in ("z", "abs_z"):
                        if values == "z":
                            _src = colocalizations_dict[stat]
                        else:
                            with _quiet():
                                _z = self.get_normalized_colocalizations(
                                    **get_kwargs, force_dict=True,)
                            _src = _z.get(stat, colocalizations_dict[stat])
                        sv = _src.mean(axis=0).abs() if sort_by == "abs_z" else _src.mean(axis=0)
                        _ascending = False
                    elif sort_by == "p":
                        if values == "p":
                            sv = colocalizations_dict[stat].mean(axis=0)
                            _ascending = False
                        else:
                            _pd = (pc_dict or {}).get(stat)
                            if _pd is None:
                                _pd = (p_dict or {}).get(stat)
                            if _pd is None:
                                # auto-fetch using same logic as values="p"
                                _mc = mc_method.replace("_", "").replace("-", "") if mc_method else None
                                with _quiet():
                                    _p_fetched = self.get_p_values(
                                        **get_kwargs, permute_what=permute_what,
                                        mc_method=_mc, force_dict=True,
                                    )
                                _pd = _p_fetched.get(stat)
                            if _pd is None:
                                raise ValueError("No p-values available for sort_by='p'.")
                            sv = _pd.mean(axis=0)
                            _ascending = True  # lower p = more significant
                    else:
                        sv = None
                    if sv is not None:
                        sorted_labels = sv.sort_values(ascending=_ascending).index.tolist()
                        orig_labels = list(colocalizations_dict[stat].columns)
                        _sort_order = [orig_labels.index(l) for l in sorted_labels]
                except _NoNullDistributionError:
                    raise
                except Exception as e:
                    lgr.warning(f"Could not compute sort order for sort_by='{sort_by}': {e}")

            _n_x = colocalizations_dict[stat].shape[1]
            if n_categories is not None and _n_x > n_categories:
                if sort_by is not None and _sort_order is not None:
                    # sort_by is set → truncation is meaningful, show top N
                    _sort_order = _sort_order[:n_categories]
                    lgr.info(
                        f"Showing top {n_categories} of {_n_x} categories "
                        f"(sorted by '{sort_by}')."
                    )
                else:
                    # no sort_by → arbitrary truncation would be misleading, skip instead
                    lgr.warning(
                        f"Plot skipped: {_n_x} categories exceed n_categories={n_categories}. "
                        f"To show the top {n_categories}, add sort_by='abs_z'. "
                        f"To show all, pass n_categories=None."
                    )
                    continue

            if kind == "categorical":
                fig_ax = _plot_categorical(
                    colocs_df=colocalizations_dict[stat],
                    stat=stat,
                    nulls_dict=nulls_dict,
                    p_df=p_dict[stat] if p_dict is not None else None,
                    pc_df=pc_dict[stat] if pc_dict is not None else None,
                    values=values,
                    # label form (e.g. "fdr_bh" -> "p_fdr‐bh"), as in the heatmap
                    mc_method=mc_method or (_get_correct_mc_method(_annot_mc)
                                            if _annot_mc else None),
                    sort_order=_sort_order,
                    annot_p=annot_p,
                    z_method=_z_method,
                    fig=fig,
                    ax=ax,
                    title=_title,
                    figsize=figsize,
                    kwargs=plot_kwargs,
                    null_kwargs=nullplot_kwargs,
                    null_style=plot_nulls if isinstance(plot_nulls, str) else None,
                    rho_is_z=_rho_is_z,
                    set_sizes=_set_sizes,
                    method=method,
                )

            if show:
                plt.show()
            out[stat] = fig_ax
            
        if len(out) ==1:
            out = out[stat]        
        return out


    # PLOT BRAIN ===================================================================================

    def plot_brain(self,
                   data="Y",
                   maps=None,
                   Y_transform=None,
                   X_reduction=None,
                   kind=None,
                   space=None,
                   surf_mesh="inflated",
                   views=None,
                   cmap=None,
                   vmin=None, vmax=None,
                   shared_colorscale=False,
                   symmetric_cmap="auto",
                   colorbar=True,
                   colorbar_label="auto",
                   ncols=1,
                   title="auto",
                   title_fontsize=None,
                   n_max=5,
                   figsize=None,
                   show=True,
                   verbose=None,
                   **kwargs):
        """Plot brain maps directly onto surfaces or anatomical volumes.

        Parameters
        ----------
        data : {"Y", "X"} or pd.DataFrame
            Which data to plot. "Y" (default) uses the fitted Y maps, "X" the
            reference maps. A DataFrame can be passed directly.
        maps : str or list, optional
            Subset of maps to plot. Matches against the DataFrame index
            (including MultiIndex levels and tuple entries).
        Y_transform : str, optional
            Y transform to apply when data="Y". Defaults to the last used transform.
        X_reduction : str, optional
            X reduction to apply when data="X". Defaults to the last used reduction.
        kind : str, optional
            Rendering mode: "glass", "slice", or "surface". Defaults to "glass".
        space : str, optional
            Parcellation space.
        surf_mesh : str
            Surface mesh ("inflated", "pial", etc.).
        views : list, optional
            Surface views to render.
        cmap : str
            Colormap.
        vmin, vmax : float, optional
            Colorscale limits.
        shared_colorscale : bool
            Share colorscale across all maps.
        symmetric_cmap : bool
            Force symmetric colorscale around zero.
        colorbar : bool
            Show colorbar.
        colorbar_label : str, default "auto"
            Label for the colorbar title. ``"auto"`` labels only values whose meaning is known:
            Y after a known transform (e.g. ``"pairedcohen"`` -> "Paired Cohen's d", ``"zscore"``
            -> "Z score") and X after ``"pca"``/``"ica"``/``"fa"`` (-> "PCA score", ...);
            untransformed Y, unreduced X, a passed DataFrame and unknown transforms get no label.
            ``""`` for no label; any other string is used as given.
        ncols : int
            Number of columns in the subplot grid.
        title : str, list, or bool, default "auto"
            Map titles. ``"auto"`` uses the map labels; pass a string, a list (one per map),
            or ``False``/``None`` for no titles.
        title_fontsize : float or str, optional
            Font size of the map titles (points or a matplotlib size name). Defaults to
            ``"large"``; increase it when many maps share a row and the figure is shown small.
        n_max : int
            Maximum number of maps to plot. Raises an error if exceeded.
        figsize : tuple, optional
            Figure size in inches.
        show : bool
            Call plt.show() after plotting.
        verbose : bool, optional
            Verbose logging. Defaults to the instance setting.
        **kwargs
            Additional keyword arguments forwarded to brainplot() and from
            there to the underlying nilearn plotting functions.

        Returns
        -------
        fig : matplotlib.Figure
        axes : list of matplotlib.Axes
        """
        verbose = set_log(lgr, self._verbose if verbose is None else verbose)
        lgr.info("*** NiSpace.plot_brain() ***")
        self._check_fit()

        Y_transform, X_reduction = self._get_last(
            Y_transform=Y_transform, X_reduction=X_reduction
        )

        # -- resolve data --
        if isinstance(data, str):
            if data.upper() == "Y":
                lgr.info(f"Plotting Y data (Y_transform='{Y_transform}').")
                with _quiet():
                    data_df = self.get_y(Y_transform=Y_transform)
            elif data.upper() == "X":
                lgr.info(f"Plotting X data (X_reduction='{X_reduction}').")
                with _quiet():
                    data_df = self.get_x(X_reduction=X_reduction)
            else:
                lgr.critical_raise(
                    f"data='{data}' not recognised. Use 'Y', 'X', or a DataFrame.",
                    ValueError,
                )
        elif isinstance(data, pd.DataFrame):
            lgr.info("Plotting custom DataFrame.")
            data_df = data
        else:
            lgr.critical_raise(
                "data must be 'Y', 'X', or a pandas DataFrame.", ValueError
            )

        # -- map selection --
        if maps is not None:
            keep = _match_maps(data_df.index, maps)
            if not keep:
                lgr.critical_raise(
                    f"No maps matching {maps!r} found in the index.", ValueError
                )
            data_df = data_df.iloc[keep]

        # -- safeguard against too many subplots --
        if len(data_df) > n_max:
            lgr.critical_raise(
                f"plot_brain: {len(data_df)} maps selected but n_max={n_max}. "
                "Subset with the maps= argument or increase n_max.",
                ValueError,
            )

        if colorbar_label == "auto":
            colorbar_label = _auto_colorbar_label(data, Y_transform, X_reduction)

        # -- call brainplot --
        fig, axes = brainplot(
            data=data_df,
            parcellation=self._parc,
            kind=kind,
            space=space,
            surf_mesh=surf_mesh,
            views=views,
            cmap=cmap,
            vmin=vmin, vmax=vmax,
            shared_colorscale=shared_colorscale,
            symmetric_cmap=symmetric_cmap,
            colorbar=colorbar,
            colorbar_label=colorbar_label,
            ncols=ncols,
            title=title,
            title_fontsize=title_fontsize,
            figsize=figsize,
            verbose=verbose,
            **kwargs,
        )

        if show:
            plt.show()
        return fig, axes


    # GET ==========================================================================================
    
    def get_x(self, X_reduction=None, maps=None, squeeze=False, verbose=None, copy=True):
        """
        Retrieve the object's X data: either the raw, fitted X, or a
        previously computed dimensionality reduction (see :meth:`reduce_x`).

        Parameters
        ----------
        X_reduction : str, optional
            Label of the reduction to retrieve (as passed to
            ``reduce_x(reduction=...)``). Defaults to the last one used, or the
            raw X data if none has been used. Raises ``KeyError`` (listing
            available labels) if the requested reduction was never computed.
        maps : str or list of str, optional
            Restrict to matching X map/set labels (exact or substring match).
        squeeze : bool, default False
            If exactly one map remains after any ``maps`` filtering, return it
            as a ``pandas.Series`` instead of a single-row DataFrame.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.
        copy : bool, default True
            Return an independent copy rather than a live reference to the
            object's internal data.

        Returns
        -------
        pandas.DataFrame or pandas.Series
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:
            X_reduction = self._get_last(X_reduction=X_reduction)
            if X_reduction is False:
                out = self._X
            else:
                try:
                    out = self._X_dimred[_get_df_string("xdimred", xdimred=X_reduction)]
                except KeyError:
                    available = "\n".join(list(self._X_dimred.keys()))
                    lgr.critical_raise(f"No X dataframe for dimensionality reduction '{X_reduction}' "
                                       f"found! Available: {available}",
                                       KeyError)

            if maps is not None:
                keep = _match_maps(out.index, maps)
                if not keep:
                    lgr.critical_raise(f"No maps matching {maps!r} found in X index.", ValueError)
                out = out.iloc[keep]

            if squeeze and len(out) == 1:
                out = out.squeeze()

            lgr.info(f"Returning X dataframe: \n{print_arg_pairs(X_reduction=X_reduction)}")
            return out.copy() if copy else out
    
    # ----------------------------------------------------------------------------------------------
    
    def get_y(self, Y_transform=None, maps=None, squeeze=False, verbose=None, copy=True):
        """
        Retrieve the object's Y data: either the raw, fitted Y, or a
        previously computed transform (see :meth:`transform_y`).

        Parameters
        ----------
        Y_transform : str, optional
            Label of the transform to retrieve (the formula string passed to
            ``transform_y(transform=...)``). Defaults to the last one used, or
            the raw Y data if none has been used. Raises ``KeyError`` (listing
            available labels) if the requested transform was never computed.
        maps : str or list of str, optional
            Restrict to matching Y map labels (exact or substring match).
        squeeze : bool, default False
            If exactly one map remains after any ``maps`` filtering, return it
            as a ``pandas.Series`` instead of a single-row DataFrame.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.
        copy : bool, default True
            Return an independent copy rather than a live reference to the
            object's internal data.

        Returns
        -------
        pandas.DataFrame or pandas.Series
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:
            Y_transform = self._get_last(Y_transform=Y_transform)
            if Y_transform is False:
                out = self._Y
            else:
                try:
                    out = self._Y_trans[_get_df_string("ytrans", ytrans=Y_transform)]
                except KeyError:
                    available = "\n".join([k.replace("ytrans-", "") for k in self._Y_trans.keys()])
                    lgr.critical_raise(f"No Y dataframe for transform '{Y_transform}' found! "
                                       f"Available: {available}",
                                       KeyError)

            if maps is not None:
                keep = _match_maps(out.index, maps)
                if not keep:
                    lgr.critical_raise(f"No maps matching {maps!r} found in Y index.", ValueError)
                out = out.iloc[keep]

            if squeeze and len(out) == 1:
                out = out.squeeze()

            lgr.info(f"Returning Y dataframe: \n{print_arg_pairs(Y_transform=Y_transform)}")
            return out.copy() if copy else out
    
    # ----------------------------------------------------------------------------------------------
         
    def get_z(self, verbose=None, copy=True):
        """
        Retrieve the object's Z (covariate) data, as originally provided at
        :meth:`fit` (or as last overwritten in place by
        :meth:`transform_z`, if used). Unlike :meth:`get_x`/:meth:`get_y`,
        there is no per-transform lookup for Z -- only the current Z is
        available.

        Parameters
        ----------
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.
        copy : bool, default True
            Return an independent copy rather than a live reference to the
            object's internal data.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ValueError
            If no Z data was ever provided.
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:
            out = self._Z
            if out is None:
                lgr.critical_raise("No Z dataframe found!",
                                   ValueError)

            lgr.info("Returning Z dataframe.")
            return out.copy() if copy else out
    
    # ----------------------------------------------------------------------------------------------
   
    def get_colocalizations(self, method=None, stats=None,
                            X_reduction=None, Y_transform=None, xsea=None,
                            normalized=False, perm=None,
                            return_nulls=False, nulls_permute_what=None, pooled_p=None,
                            maps_method=None, force_dict=False, verbose=None, copy=True):
        """
        Retrieve a stored :meth:`colocalize` result (or, with
        ``normalized=True``, a stored :meth:`normalize_colocalizations`
        result -- this is what :meth:`get_normalized_colocalizations` calls
        under the hood).

        Parameters
        ----------
        method, X_reduction, Y_transform, xsea : optional
            Identify which stored result to retrieve; see :meth:`colocalize`.
            All default to the last-used values.
        stats : str or list of str, optional
            Which statistic(s) to retrieve (e.g. ``"rho"``, ``"beta"``).
            Defaults to all stats produced by ``method`` (or, if
            ``normalized=True``, only the subset for which a null distribution
            exists).
        normalized : bool, default False
            Retrieve the null-normalized z-scores from
            :meth:`normalize_colocalizations` instead of the raw observed
            statistics. Raises ``KeyError`` if that hasn't been run.
        perm : str, optional
            Which permutation ("what") the retrieved normalized result was
            computed against; see :meth:`permute`. Only relevant with
            ``normalized=True``. Defaults to the last-used value. The generic
            ``"maps"`` resolves as in :meth:`get_p_values`.
        return_nulls : bool, default False
            Also return the null colocalization distributions alongside the
            observed statistics, as a ``(colocalizations, nulls)`` tuple. The nulls
            of ``nulls_permute_what`` (default: the last permutation). Raises
            ``KeyError`` if these nulls were not stored, ``ValueError`` for PaSTA
            (no null distribution).

            .. versionchanged:: 0.1.0
               Renamed from ``get_nulls``.
        nulls_permute_what : str, optional
            Which permutation's null distributions to fetch when
            ``return_nulls=True`` (e.g. ``"xmaps"``, ``"groups"``, ``"sets"``,
            ``"pairs"``; see :meth:`permute`'s ``what`` argument). Defaults to the
            last-used value. The generic ``"maps"`` resolves as in :meth:`get_p_values`.
        pooled_p : bool or str, optional
            Pooling mode used for the stored null distribution being
            retrieved; see :meth:`permute`. Defaults to the last-used value.
        maps_method : str or tuple, optional
            Null method of the map permutation whose normalized
            colocalizations or nulls to fetch; resolves as in
            :meth:`get_p_values`.
        force_dict : bool, default False
            Always return a dict even when only one statistic is retrieved.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.
        copy : bool, default True
            Return independent copies rather than live references to the
            object's internal data. Only applies to the non-``normalized``
            path; normalized results are always returned as copies.

        Returns
        -------
        pandas.DataFrame or dict of pandas.DataFrame, or a tuple thereof
            A dict of ``{stat: DataFrame}`` if more than one ``stats`` entry is
            retrieved or ``force_dict=True``, otherwise a single DataFrame.
            If ``return_nulls=True``, a ``(colocalizations, nulls)`` tuple is
            returned instead. See :meth:`colocalize`'s Returns section --
            ``"rho"`` (pearson/spearman) is on the Fisher-z scale by
            default (that call's ``r_to_z``, not re-resolved here), same key
            name regardless of scale.
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:

            method, X_reduction, Y_transform, xsea = self._get_last(
                method=method,
                X_reduction=X_reduction,
                Y_transform=Y_transform,
                xsea=xsea,
            )

            if normalized:
                perm = self._get_last(perm=perm)
                pooled_p = self._resolve_pooled_p(pooled_p, method, perm, xsea, X_reduction,
                                                  Y_transform, maps_method=maps_method)
                perm =self._resolve_permute_what(perm, method, xsea, X_reduction, Y_transform,
                                                  pooled_p)
                null = self._resolve_null(maps_method, method, perm, xsea, X_reduction,
                                          Y_transform, pooled_p)
                if null == "pasta":
                    lgr.critical_raise(_PASTA_NO_NULLS, _NoNullDistributionError)
                if stats is None:
                    stats = _get_coloc_stats(method, permuted_only=True)
                elif isinstance(stats, str):
                    stats = [stats]
                else:
                    stats = list(stats).copy()
                out = dict()
                for stat in stats:
                    z_str = _get_df_string(
                        "z",
                        xdimred=X_reduction, ytrans=Y_transform,
                        method=method, stat=stat,
                        xsea=xsea, perm=perm, null=null, pooled_p=pooled_p,
                    )
                    if z_str not in self._z_colocs:
                        lgr.critical_raise(
                            f"Normalized colocalizations for '{z_str}' not found. "
                            "Run normalize_colocalizations() first.",
                            KeyError
                        )
                    out[stat] = self._z_colocs[z_str].copy()
                if not force_dict and len(out) == 1:
                    out = out[stats[0]]
                lgr.info(f"Returning z-scored colocalizations.")
                return out

            if stats is None:
                stats = _get_coloc_stats(method)
            elif isinstance(stats, str):
                stats = [stats]
            else:
                stats = list(stats).copy()

            coloc_keys = list(self._colocs.keys())

            out = dict()
            for stat in stats:
                coloc_str = _get_df_string(
                    "coloc",
                    xdimred=X_reduction,
                    ytrans=Y_transform,
                    method=method,
                    stat=stat,
                    xsea=xsea
                )
                if coloc_str not in coloc_keys:
                    if method=="mlr" and \
                        any([f"stat-{s}" not in coloc_str for s in ["individual", "intercept"]]):
                        stats.remove(stat)
                        continue
                    else:
                        available = "\n".join(coloc_keys)
                        lgr.critical_raise(f"Colocalizations for '{coloc_str}' not found! "
                                           f"Available: {available}",
                                           KeyError)
                out[stat] = self._colocs[coloc_str].copy() if copy else self._colocs[coloc_str]
        
            if return_nulls:
                # default: the last permutation, as in get_p_values()
                nulls_permute_what = self._get_last(perm=nulls_permute_what)
                if nulls_permute_what is None:
                    lgr.critical_raise("return_nulls=True: no permutation results. Run permute() "
                                       "first, or pass 'nulls_permute_what'.", KeyError)
                pooled_p = self._resolve_pooled_p(pooled_p, method, nulls_permute_what, xsea,
                                                  X_reduction, Y_transform, maps_method=maps_method)
                nulls_permute_what = self._resolve_permute_what(
                    nulls_permute_what, method, xsea, X_reduction, Y_transform, pooled_p)
                null = self._resolve_null(maps_method, method, nulls_permute_what, xsea,
                                          X_reduction, Y_transform, pooled_p)
                if nulls_permute_what not in ["groups", "groupsxmaps", "groupssets",
                                              "xmaps", "ymaps", "xymaps", "ymapssets",
                                              "sets", "pairs"]:
                    lgr.critical_raise("If 'return_nulls' is True, 'nulls_permute_what' must be one of "
                                       "{'groups', '{x|y|xy}maps', 'sets', 'pairs'}!",
                                       ValueError)
                out_null = None

                # pairs permutation: null stored as flat array in self._nulls["pairs_null"]
                if nulls_permute_what == "pairs":
                    null_str = _get_df_string(
                        "null",
                        xdimred=X_reduction,
                        ytrans=Y_transform,
                        method=method,
                        xsea=xsea,
                        perm="pairs",
                        pooled_p=pooled_p,
                    )
                    _pairs_cache = self._nulls.get("pairs_null", {}).get(null_str)
                    if _pairs_cache is None:
                        lgr.critical_raise(
                            f"Pairs null distribution for '{null_str}' not found. "
                            "Run permute(what='pairs') first.", KeyError)
                    else:
                        _null_dist = _pairs_cache["null_dist"]   # (n_perm,)
                        out_null = {
                            stat: {"within_pair": _null_dist[np.newaxis, :]}
                            for stat in stats
                        }

                else:
                    null_str = _get_df_string(
                        "null",
                        xdimred=X_reduction,
                        ytrans=Y_transform,
                        method=method,
                        xsea=xsea,
                        perm=nulls_permute_what,
                        null=null,
                        pooled_p=pooled_p,
                    )
                    if null == "pasta":
                        lgr.critical_raise("PaSTA (maps_method='pasta') is a parametric test and "
                                           "has no null distribution.", ValueError)
                    elif null_str not in self._nulls["_colocs"].keys():
                        available = "\n".join(list(self._nulls["_colocs"].keys()))
                        lgr.critical_raise(f"Null colocalizations for '{null_str}' not found! "
                                           f"Available: {available}", KeyError)
                    else:
                        nulls = self._nulls["_colocs"][null_str].copy()

                        out_null = dict()
                        n_nulls = len(nulls)
                        with _quiet():
                            idx = self.get_p_values(method, nulls_permute_what, _COLOC_METHODS[method][0],
                                                    xsea,
                                                    pooled_p=pooled_p, maps_method=null,
                                                    X_reduction=X_reduction,
                                                    Y_transform=Y_transform).index
                        for stat in stats:

                            if out[stat].shape[1] == 1:
                                out_null[stat] = pd.DataFrame(
                                    {i: nulls[i][stat][:, 0] for i in range(n_nulls)},
                                    index=idx
                                )

                            else:
                                out_null[stat] = dict()
                                for i_x, x in enumerate(out[stat].columns):
                                    out_null[stat][x] = pd.DataFrame(
                                        {i: nulls[i][stat][:, i_x] for i in range(n_nulls)},
                                        index=idx
                                    )
                
            # force return as dict if requested
            if not force_dict:
                if len(out)==1:
                    out = out[stats[0]]
                
                    if "out_null" in locals() and out_null is not None:
                        out_null = out_null[stats[0]]
        
            string = print_arg_pairs(method=method, xsea=xsea, X_reduction=X_reduction, 
                                     Y_transform=Y_transform)
            lgr.info(f"Returning colocalizations: \n{string}")
            return (out, out_null) if return_nulls else out  
    
    # ----------------------------------------------------------------------------------------------
    
    def get_p_values(self, method=None, permute_what=None, stats=None, xsea=None,
                     mc_method=None, pooled_p=None, maps_method=None,
                     X_reduction=None, Y_transform=None, force_dict=False, verbose=None, copy=True):
        """
        Retrieve p-values computed by :meth:`permute`, uncorrected by default,
        or a specific multiple-comparisons-corrected result previously produced
        by :meth:`correct_p`.

        Parameters
        ----------
        method, X_reduction, Y_transform, xsea : optional
            Identify which stored colocalization result the p-values belong to;
            see :meth:`colocalize`. All default to the last-used values.
        permute_what : str, optional
            Which permutation ("what") the p-values were computed against, see
            :meth:`permute`'s ``what`` argument. Defaults to the last-used
            value. Map permutations are stored by permuted side (``"xmaps"``,
            ``"ymaps"``, ``"xymaps"``); the generic ``"maps"`` resolves to
            whichever of these exists and raises if more than one does.
        stats : str or list of str, optional
            Which statistic(s)' p-values to retrieve. Defaults to all stats for
            which a permutation null exists.
        mc_method : str, optional
            Which correction to retrieve, as passed to
            ``correct_p(mc_method=...)``. Defaults to ``None``, which retrieves
            the **uncorrected** p-values (the default, and the input
            :meth:`correct_p` itself corrects) -- not the last-used correction;
            for that, use :meth:`get_corrected_p_values`.
        pooled_p : bool or str, optional
            Pooling mode used for the stored result being retrieved; see
            :meth:`permute`. Defaults to the last-used value.
        maps_method : str or tuple, optional
            Null method of a map permutation, as passed to
            ``permute(maps_method=...)`` (aliases accepted, e.g. ``"spin"``).
            Results of different null methods are stored side by side.
            Defaults to the last-used method if results exist for it, else the
            only one stored; raises if several exist. Ignored for permutations
            without maps (groups, sets, pairs).
        force_dict : bool, default False
            Always return a dict even when only one statistic is retrieved.
        verbose : bool, optional
            Print progress messages. Defaults to the value set at init.
        copy : bool, default True
            Return independent copies rather than live references to the
            object's internal data.

        Returns
        -------
        pandas.DataFrame or dict of pandas.DataFrame
            A dict of ``{stat: DataFrame}`` if more than one statistic is
            retrieved or ``force_dict=True``, otherwise a single DataFrame.

        Raises
        ------
        KeyError
            If the requested combination was never computed (e.g.
            :meth:`permute` was never run).
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:

            method, X_reduction, Y_transform, xsea, permute_what = self._get_last(
                method=method,
                X_reduction=X_reduction,
                Y_transform=Y_transform,
                xsea=xsea,
                perm=permute_what,
            )
            pooled_p = self._resolve_pooled_p(pooled_p, method, permute_what, xsea, X_reduction,
                                              Y_transform, maps_method=maps_method)

            if mc_method is not None:
                mc_method = _get_correct_mc_method(mc_method).replace("-", "").replace("_", "")

            permute_what = self._resolve_permute_what(permute_what, method, xsea, X_reduction,
                                                      Y_transform, pooled_p)
            null = self._resolve_null(maps_method, method, permute_what, xsea, X_reduction,
                                      Y_transform, pooled_p, mc_method, stats)
            self._check_permute(method, permute_what, mc_method, xsea, stats, X_reduction, Y_transform,
                                pooled_p=pooled_p, null=null)

            if stats is None:
                stats = _get_coloc_stats(method, permuted_only=True)
            elif isinstance(stats, str):
                stats = [stats]
        
            out = dict()
            for stat in stats:
                p_str = _get_df_string(
                    "p",
                    xdimred=X_reduction,
                    ytrans=Y_transform,
                    method=method,
                    stat=stat,
                    xsea=xsea,
                    perm=permute_what,
                    null=null,
                    pooled_p=pooled_p,
                    mc=mc_method,
                )
                if p_str not in self._p_colocs.keys():
                    if "coloc-mlr_stat-individual" in p_str:
                        continue
                    else:
                        available = "\n".join(list(self._p_colocs.keys()))
                    lgr.critical_raise(f"Colocalization p values for '{p_str}' not found. "
                                       f"Available: {available}",
                                       KeyError)
                out[stat] = self._p_colocs[p_str].copy() if copy else self._p_colocs[p_str]
                
            if not force_dict:
                if len(out)==1:
                    out = out[list(out.keys())[0]]
        
            string = print_arg_pairs(method=method, permute_what=permute_what, xsea=xsea,
                                     maps_method=null, mc_method=mc_method,
                                     X_reduction=X_reduction, Y_transform=Y_transform)
            lgr.info(f"Returning p values: \n{string}")
            return out

    # ----------------------------------------------------------------------------------------------

    def get_corrected_p_values(self, mc_method=None, **kwargs):
        """
        Shortcut for :meth:`get_p_values` that defaults ``mc_method`` to
        whichever correction was last used in :meth:`correct_p`, instead of
        ``get_p_values``'s own default of retrieving the uncorrected p-values.

        Parameters
        ----------
        mc_method : str, optional
            Defaults to the last correction method used in :meth:`correct_p`.
            Raises ``ValueError`` if :meth:`correct_p` was never run.
        **kwargs
            Forwarded to :meth:`get_p_values` (``method``, ``permute_what``,
            ``stats``, ``xsea``, ``pooled_p``, ``X_reduction``, ``Y_transform``,
            ``force_dict``, ``verbose``, ``copy``).

        Returns
        -------
        pandas.DataFrame or dict of pandas.DataFrame
            See :meth:`get_p_values`.
        """
        mc_method = self._get_last(mc_method=mc_method)
        if mc_method is None:
            lgr.critical_raise(
                "No corrected p values found. Run correct_p() first.",
                ValueError
            )
        mc_method = _get_correct_mc_method(mc_method)
        return self.get_p_values(mc_method=mc_method, **kwargs)

    # ----------------------------------------------------------------------------------------------

    def get_normalized_colocalizations(self, **kwargs):
        """
        Shortcut for ``get_colocalizations(normalized=True, ...)`` -- retrieves
        the null-normalized z-scores produced by
        :meth:`normalize_colocalizations`.

        Parameters
        ----------
        **kwargs
            Forwarded to :meth:`get_colocalizations` (``method``, ``stats``,
            ``X_reduction``, ``Y_transform``, ``xsea``, ``perm``, ``return_nulls``,
            ``nulls_permute_what``, ``pooled_p``, ``force_dict``, ``verbose``).

        Returns
        -------
        pandas.DataFrame or dict of pandas.DataFrame
            See :meth:`get_colocalizations`.
        """
        return self.get_colocalizations(normalized=True, **kwargs)

    # SAVE, LOAD, COPY =============================================================================

    def to_pickle(self, filepath, save_nulls=True, verbose=None):
        """
        Save the NiSpace object to a pickle file.

        Parameters
        ----------
        filepath : str or path-like
            Filepath to save the NiSpace object to.
        save_nulls : bool, optional
            Whether to save the null distributions. Defaults to True. If False, null
            colocalizations are dropped, which substantially reduces file size but prevents
            running correct_p('maxT'), correct_p('step_maxT'), or normalize_colocalizations()
            after reloading. Call those methods before saving if you intend to drop nulls.
        verbose : bool, optional
        """
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:
            # remove nulls (very large depending on number of permutations) if requested
            self_save = self.copy()
            if not save_nulls:
                self_save._nulls = {
                    "_colocs": {}
                }
            # colocalization closures are not saved: dill pickles them by value, i.e. as raw
            # bytecode, which is Python-version-specific -- a pickle written under one Python
            # version would restore broken functions under another. from_pickle() rebuilds
            # them from the stored per-method kwargs instead.
            self_save._colocs_fun = {}

            # save
            to_pickle(self_save, filepath, use_dill=True)
            lgr.debug(f"Saved NiSpace object to {filepath}.")

    # ----------------------------------------------------------------------------------------------

    def copy(self, deep=True, verbose=True):
        """
        Duplicate this NiSpace object, e.g. to try an alternative analysis
        branch without mutating the original.

        Parameters
        ----------
        deep : bool, default True
            If True, recursively duplicate everything (all stored X/Y/Z data,
            colocalizations, nulls, p-values, etc.) so the copy shares no
            mutable state with the original. If False, only the top-level
            object is duplicated -- its attributes still reference the same
            underlying dicts/DataFrames as the original, so in-place mutation
            of e.g. a shared dict would affect both.
        verbose : bool, default True
            Print progress messages.

        Returns
        -------
        NiSpace
            The duplicated object.
        """
        with _verbose_scope(verbose):
            if deep==True:
                return copy.deepcopy(self)
            else:
                return copy.copy(self)
            
    # ----------------------------------------------------------------------------------------------

    @staticmethod 
    def from_pickle(filepath, verbose=True):
        """
        Load a NiSpace object from a pickle file.

        Parameters
        ----------
        filepath : str or path-like
            Filepath to load the NiSpace object from.
        verbose : bool, optional
            Whether to print verbose output. Defaults to True.

        Returns
        -------
        nispace_object : NiSpace
            The loaded NiSpace object.
        """
        with _verbose_scope(verbose) as verbose:

            # load
            nispace_object = from_pickle(filepath, use_dill=True)
            lgr.debug(f"Loaded NiSpace object from {filepath}.")

            # migrate legacy null map storage (pre-NullMaps refactor)
            _mn = nispace_object._nulls.get("maps_null")
            if isinstance(_mn, dict):
                lgr.info("Migrating legacy null maps dict to NullMaps.")
                method = nispace_object._nulls.pop("maps_null_method", None)
                nispace_object._nulls["maps_null"] = NullMaps.from_dict(_mn, null_method=method)
            elif isinstance(_mn, NullMaps) and _mn.null_method is None:
                # intermediate pickle: NullMaps present but null_method not yet an attribute
                nispace_object._nulls["maps_null"].null_method = \
                    nispace_object._nulls.pop("maps_null_method", None)
            # clean up keys superseded by NullMaps attributes
            nispace_object._nulls.pop("maps_null_which", None)  # now NullMaps.null_which
            nispace_object._nulls.pop("maps_spin", None)        # now _parc_spin_mat

            # pickles from development versions before 0.1.0 lack the stored colocalization
            # settings (and use older result keys): no migration, clear error instead
            if not hasattr(nispace_object, "_coloc_seed_by_method"):
                lgr.critical_raise(
                    f"'{filepath}' was saved by a NiSpace development version before 0.1.0 and "
                    "cannot be loaded by this version. Re-run the analysis, or load it with "
                    "the version that saved it.", ValueError)

            # rebuild colocalization closures with the current code: to_pickle() does not save
            # them (dill stores closures as bytecode, which breaks across Python versions)
            nispace_object._colocs_fun = {}
            for method in nispace_object._coloc_kwargs_by_method:
                nispace_object._colocs_fun[method] = nispace_object._build_colocs_fun(method)

            # return
            return nispace_object

    # ----------------------------------------------------------------------------------------------

    def save(self, filepath, save_nulls=True, verbose=None):
        """
        Save the NiSpace object to a pickle file. Alias of :meth:`to_pickle`.
        """
        self.to_pickle(filepath, save_nulls=save_nulls, verbose=verbose)

    @staticmethod
    def load(filepath, verbose=True):
        """
        Load a NiSpace object from a pickle file. Alias of :meth:`from_pickle`.
        """
        return NiSpace.from_pickle(filepath, verbose=verbose)

    # ----------------------------------------------------------------------------------------------

    def _build_colocs_fun(self, method):
        """Rebuild the per-row colocalization closure for `method` from the settings
        stored by colocalize() (see from_pickle())."""
        kwargs = {k: v for k, v in self._coloc_kwargs_by_method[method].items()
                  if k not in ("rank", "regress_z", "zy_matched")}
        return _get_colocalize_fun(
            method=method,
            seed=self._coloc_seed_by_method.get(method, self._seed),
            verbose=False,
            dtype=self._dtype,
            **kwargs
        )


    # PRIVATE METHODS ==============================================================================
    
    def _check_fit(self, raise_error=True):
        if not (hasattr(self, "_X") | hasattr(self, "_Y")):
            if raise_error:
                lgr.critical_raise("Input data ('X', 'Y') not found. Did you run NiSpace.fit()?!",
                               ValueError)
            else:
                return False
        else:
            return True
    
    # ----------------------------------------------------------------------------------------------
    
    def _get_transform_design(self, Y_transform):
        """Groups/subjects a stored Y transform was computed with (see transform_y()).

        Objects pickled before the design was stored per transform fall back to the
        object-level attributes of the last transform_y() call."""
        df_str = _get_df_string("ytrans", ytrans=Y_transform)
        design = getattr(self, "_Y_trans_design", {}).get(df_str)
        if design is None:
            design = {
                "groups_no_nan": getattr(self, "_groups_no_nan", None),
                "groups_nan_idc": getattr(self, "_groups_nan_idc", None),
                "groups_levels": getattr(self, "_groups_levels", None),
                "subjects_no_nan": getattr(self, "_subjects_no_nan", None),
                "dependent": None,
                "y_hash": None,
            }
        return design

    def _get_group_nulls(self, Y_transform, n_perm, seed=None, n_proc=None, groups_kwargs=None,
                         memmap_path=None, use_existing=True, require_valid_covariates=False,
                         verbose=None, desc="Null transformations"):
        """Group-permutation null maps of a Y transform, shared by permute(what="groups") and
        compare_within_region().

        Labels are shuffled (swapped within subjects for dependent designs); after between-subject
        covariate regression in clean_y(), the Freedman-Lane permutation is used instead (see
        nispace.core.group_nulls). Cached in ``self._nulls["groups_null"]`` and reused when the
        transform, its groups/subjects, Y, the covariates, the permutation settings and -- if
        `seed` is given -- the seed match, and the cache has at least `n_perm` permutations.

        Returns
        -------
        NullMaps
            (n_contrasts, n_perm, n_parcels); the first `n_perm` permutations of the cache.
        """
        Y_transform = _lower_strip_ws(Y_transform)
        n_proc = self._n_proc if n_proc is None else n_proc
        verbose = self._verbose if verbose is None else verbose
        groups_kwargs = dict(groups_kwargs or {})
        _check_kwargs(lgr, groups_kwargs, {"dependent", "strategy"}, "Group permutation",
                      prefix="groups_")
        groups_kwargs = {"dependent": "auto", "strategy": "shuffle"} | groups_kwargs
        self._check_transform(Y_transform)
        design = self._get_transform_design(Y_transform)
        groups = design["groups_no_nan"]
        if groups is None:
            lgr.critical_raise(f"Y transform '{Y_transform}' was computed without groups; group "
                               "permutation needs a two-group or two-session comparison (e.g. "
                               "'hedges(a,b)') and the 'groups' passed to transform_y().",
                               ValueError)
        nan_idc = design["groups_nan_idc"]
        keep = ~np.asarray(nan_idc, dtype=bool)
        subjects = design["subjects_no_nan"]

        # observed transform and current Y must belong together
        y_hash = _hash_arrays(np.asarray(self._Y, dtype=self._dtype))
        if design["y_hash"] is not None and design["y_hash"] != y_hash:
            lgr.critical_raise(f"Y changed after transform_y('{Y_transform}') (e.g. by clean_y()). "
                               "The observed transform no longer matches Y; re-run transform_y().",
                               ValueError)

        # transform function and dependent (within-subject) vs. independent groups
        Y_transform_ab = Y_transform
        if design["groups_levels"] is not None:
            Y_transform_ab = _resolve_group_labels(Y_transform, design["groups_levels"])
        apply_transform, dependent = _get_transform_fun(Y_transform_ab, return_df=False,
                                                        return_dependent=True, dtype=self._dtype,
                                                        ignore_nan_warnings=True)
        if groups_kwargs["dependent"] not in ["auto", True, False]:
            lgr.critical_raise("'groups_dependent' must be True, False or 'auto', not "
                               f"{groups_kwargs['dependent']!r}.", ValueError)
        if groups_kwargs["dependent"] == "auto":
            groups_kwargs["dependent"] = dependent
        dependent = groups_kwargs["dependent"]
        strategy = groups_kwargs["strategy"]

        # null scheme: label shuffling, or Freedman-Lane after between-subject covariates
        steps = getattr(self, "_clean_y_between_steps", None) or []
        scheme = "labels"
        if steps:
            if getattr(self, "_clean_y_fl_valid", True):
                scheme = "freedman-lane"
            elif require_valid_covariates:
                lgr.critical_raise("A within-map regression was applied after the between-subject "
                                   "covariate regression, so the group permutation can't account "
                                   "for the covariates. Regress 'within' before 'between' (one "
                                   "clean_y(how=['within', 'between']) call does this).",
                                   ValueError)
            else:
                lgr.warning("Group permutation shuffles labels of the covariate-cleaned Y: a "
                            "within-map regression after the between-subject regression can't be "
                            "replayed. Per-parcel p-values would be too small if covariates are "
                            "associated with group.")

        seed_used = seed if seed is not None else self._seed
        fingerprint = {
            "transform": Y_transform,
            "design": _hash_arrays(groups, nan_idc, subjects),
            "y_hash": y_hash,
            "dependent": bool(dependent),
            "strategy": strategy,
            "scheme": scheme,
            "covariates": _between_steps_hash(steps) if scheme == "freedman-lane" else "none",
        }

        # cache
        cached = self._nulls.get("groups_null")
        info = self._nulls.get("groups_null_info")
        if (use_existing and cached is not None and info is not None
                and all(info.get(k) == v for k, v in fingerprint.items())
                and (seed is None or info.get("seed") == seed)
                and cached.n_perm >= n_perm):
            lgr.info(f"Using cached group permutation null maps ({cached.n_perm} permutations"
                     f"{f', using the first {n_perm}' if cached.n_perm > n_perm else ''}).")
            if cached.n_perm == n_perm:
                return cached
            return NullMaps(cached.data[:, :n_perm, :], cached.labels, null_method=cached.null_method,
                            null_type="group", warn_large=False)

        # generate
        Y_obs = np.asarray(self._Y, dtype=self._dtype)[keep]
        fl = None
        if scheme == "freedman-lane":
            names = [n for st in steps for n in st["nuisance_names"]]
            fl = _FreedmanLane(steps[0]["Y_pre"], steps, keep,
                               subjects=subjects if dependent else None, dtype=self._dtype)
            lgr.info(f"Freedman-Lane group permutation: residuals of Y ~ covariates "
                     f"({', '.join(names) if names else 'none'}) are permuted"
                     f"{' within subjects' if dependent else ''} and the covariate regression is "
                     "repeated for every permutation.")
            if dependent and names:
                N_keep = np.column_stack([st["nuisance"] for st in steps])[keep]
                const = [n for n, col in zip(names, N_keep.T)
                         if all(np.unique(col[subjects == s_]).size <= 1 for s_ in np.unique(subjects))]
                if const:
                    lgr.info(f"Covariates constant within subjects drop out of the dependent-"
                             f"groups comparison: {', '.join(const)}.")
            if fl.perm_pos.size < keep.sum():
                lgr.info(f"{keep.sum() - fl.perm_pos.size} map(s) with missing covariates are "
                         "left out of the permutation.")
        else:
            lgr.info(f"Group permutation: {'dependent' if dependent else 'independent'} groups, "
                     f"{strategy}.")
        if dependent and subjects is None:
            lgr.critical_raise("Group permutation with dependent groups requires 'subjects' in "
                               "transform_y().", ValueError)
        cube = generate_group_nulls(
            Y_obs, groups, subjects, apply_transform, n_perm=n_perm,
            seed=seed_used, n_proc=n_proc, dependent=dependent, strategy=strategy, fl=fl,
            memmap_path=memmap_path, desc=desc, verbose=verbose,
        )
        labels = list(self._Y_trans[_get_df_string("ytrans", ytrans=Y_transform)].index)
        null_maps = NullMaps(cube, labels=labels, null_method=Y_transform, null_type="group")
        self._nulls["groups_null"] = null_maps
        self._nulls["groups_null_info"] = fingerprint | {"seed": seed_used}
        return null_maps

    def _check_transform(self, ytrans=False, raise_error=True):
        y_str = _get_df_string("ytrans", ytrans=ytrans)
        lgr.debug(y_str)
        if y_str not in self._Y_trans.keys():
            if raise_error:
                lgr.critical_raise(f"Y transform = '{ytrans}' not found. Did you run "
                                   f"NiSpace.transform_y()?!",
                                   KeyError)
            else:
                return False
        else:
            return True
         
    # ----------------------------------------------------------------------------------------------
    
    def _check_colocalize(self, method, stats=None, xdimred=False, ytrans=False, xsea=False, 
                          raise_error=True):
        if stats is None:
            stats = _get_coloc_stats(method, drop_optional=True)
        elif isinstance(stats, str):
            stats = [stats]
            
        for stat in stats:
            coloc_str = _get_df_string("coloc", xdimred=xdimred, ytrans=ytrans, method=method, 
                                       stat=stat, xsea=xsea) 
            lgr.debug(coloc_str)
            if coloc_str not in self._colocs.keys():
                if raise_error:
                    lgr.critical_raise(
                        f"Colocalizations for method = '{method}', stat = '{stat}', "
                        f"X dimensionality reduction = '{xdimred}', and Y transform = '{ytrans}' "
                        f"not found. Did you run NiSpace.colocalize()?!",
                        KeyError
                    )
                else:
                    return False
                
        return True
    
    # ----------------------------------------------------------------------------------------------
    
    def _check_permute(self, method, permute_what, mc_method=None, xsea=False,
                       stats=None, xdimred=False, ytrans=False, pooled_p=False, raise_error=True,
                       null=None):
        """Do p-values exist for this context? ``null=None`` matches any maps null method
        (and keys without one), a label matches only that null method."""
        if stats is None:
            stats = _get_coloc_stats(method, drop_optional=True, permuted_only=True)
        elif isinstance(stats, str):
            stats = [stats]

        stored_any_null = None
        for stat in stats:
            p_str = _get_df_string("p", xdimred=xdimred, ytrans=ytrans, method=method, stat=stat,
                                    perm=permute_what, pooled_p=pooled_p, mc=mc_method, xsea=xsea,
                                    null=null).lower()
            lgr.debug(p_str)
            if null is None:
                if stored_any_null is None:
                    stored_any_null = {_strip_null_field(k) for k in self._p_colocs}
                found = p_str in stored_any_null
            else:
                found = p_str in self._p_colocs
            if not found:
                if raise_error:
                    lgr.critical_raise(
                        f"P values for permute_what = '{permute_what}', method = '{method}', "
                        f"stat = '{stat}', xsea = {xsea}, X dimensionality reduction = '{xdimred}', "
                        f"Y transform = '{ytrans}', maps null method = '{null}', and "
                        f"mc_method = '{mc_method}' not found. Did you run NiSpace.permute()?!",
                        KeyError
                    )
                else:
                    return False
                
        return True

    def _resolve_null(self, maps_method, method, permute_what, xsea=False, X_reduction=None,
                      Y_transform=None, pooled_p=False, mc_method=None, stats=None):
        """Resolve the maps null method label of stored results (the "null" key field) for a
        getter. Permutations without maps (groups, sets, pairs) have none -> None. Otherwise:
        the requested method if results exist for it; for maps_method=None the last-used
        method if results exist for it, else the only stored one; raise if several exist."""
        if not isinstance(permute_what, str) or "maps" not in permute_what:
            return None
        if stats is None:
            stats = _get_coloc_stats(method, drop_optional=True, permuted_only=True)
        elif isinstance(stats, str):
            stats = [stats]
        p_str = _get_df_string("p", xdimred=X_reduction, ytrans=Y_transform, method=method,
                               stat=stats[0], perm=permute_what, pooled_p=pooled_p,
                               mc=mc_method, xsea=xsea).lower()
        found = []
        for k in self._p_colocs:
            if _strip_null_field(k) == p_str:
                lbl = _parse_df_string(k).get("null")
                if lbl is not None and lbl not in found:
                    found.append(lbl)
        if maps_method is not None:
            label = _maps_null_label(maps_method)
            if label not in found:
                lgr.critical_raise(
                    f"No results for maps null method '{maps_method}' (permute_what = "
                    f"'{permute_what}', method = '{method}'). Available: {found or 'none'}.",
                    KeyError
                )
            return label
        last = self._last_settings.get("maps_method")
        if last in found:
            return last
        if len(found) > 1:
            lgr.critical_raise(
                f"maps null method is ambiguous for permute_what = '{permute_what}', method = "
                f"'{method}': results exist for {found}. Pass maps_method explicitly.",
                ValueError
            )
        if found:
            if last is not None:
                lgr.info(f"Resolved maps null method '{found[0]}' for permute_what = "
                         f"'{permute_what}' (last used: '{last}').")
            return found[0]
        return None

    def _resolve_permute_what(self, permute_what, method, xsea=False, X_reduction=None,
                              Y_transform=None, pooled_p=False):
        """Resolve the generic "maps" shorthand (also within combos, e.g. "groupsmaps") to
        the stored "xmaps"/"ymaps"/"xymaps" variant. permute() stores maps results under the
        permuted side, so "maps" is only resolvable if exactly one variant exists for the given
        context; ambiguity raises instead of silently picking one (X and Y nulls can differ
        substantially). All other values are returned unchanged."""
        if not isinstance(permute_what, str):
            return permute_what
        permute_what = permute_what.lower()
        if not re.search(r"(?<![xy])maps", permute_what):
            return permute_what
        candidates = [re.sub(r"(?<![xy])maps", f"{w}maps", permute_what) for w in ("x", "y", "xy")]
        found = [
            c for c in candidates
            if self._check_permute(method, c, xsea=xsea, xdimred=X_reduction, ytrans=Y_transform,
                                   pooled_p=pooled_p, raise_error=False)
        ]
        if not found:
            lgr.critical_raise(
                f"No permutation results for permute_what = '{permute_what}' (checked {candidates}) "
                f"with method = '{method}', xsea = {xsea}, X dimensionality reduction = "
                f"'{X_reduction}', Y transform = '{Y_transform}'. Did you run NiSpace.permute()?!",
                KeyError
            )
        if len(found) > 1:
            lgr.critical_raise(
                f"permute_what = '{permute_what}' is ambiguous: results exist for {found}. "
                "Pass one of them explicitly.",
                ValueError
            )
        lgr.info(f"Resolved permute_what = '{permute_what}' to '{found[0]}'.")
        return found[0]

    def _resolve_pooled_p(self, pooled_p, method, permute_what, xsea=False, X_reduction=None,
                          Y_transform=None, maps_method=None):
        """Resolve pooled_p=None for a getter. The last-used pooled_p belongs to the last
        permute() call, whose permutation type may differ from the requested one (e.g.,
        permute("groups") forces "mean", while an earlier permute("maps") may be unpooled).
        Use the last value if results exist for it, otherwise the only stored variant;
        raise if several variants exist. If none exists, return the last value so the
        caller raises its usual "not found" error."""
        if pooled_p is not None:
            return pooled_p
        if maps_method is not None and _maps_null_label(maps_method) == "pasta":
            return False  # PaSTA p-values are always per Y x X pair
        last = self._get_last(pooled_p=None)
        if not isinstance(permute_what, str):
            return last
        perm = permute_what.lower()
        if re.search(r"(?<![xy])maps", perm):
            perms = [re.sub(r"(?<![xy])maps", f"{w}maps", perm) for w in ("x", "y", "xy")]
        else:
            perms = [perm]

        def _exists(pp):
            return any(self._check_permute(method, p, xsea=xsea, xdimred=X_reduction,
                                           ytrans=Y_transform, pooled_p=pp, raise_error=False)
                       for p in perms)

        if _exists(last):
            return last
        found = [pp for pp in (False, "mean", "median") if pp != last and _exists(pp)]
        if len(found) > 1:
            lgr.critical_raise(
                f"pooled_p is ambiguous for permute_what = '{permute_what}': results exist "
                f"for pooled_p = {found}. Pass one of them explicitly.",
                ValueError
            )
        if found:
            lgr.info(f"Resolved pooled_p = {found[0]!r} for permute_what = '{permute_what}' "
                     f"(last used: {last!r}).")
            return found[0]
        return last

    # ----------------------------------------------------------------------------------------------

    def _get_last(self, **kwargs):
        out = []
        for arg, value in kwargs.items():
            if not arg in self._last_settings:
                lgr.critical_raise(f"Last setting for '{arg}' not found. "
                                   f"Available: {list(self._last_settings.keys())}")
            else:
                if value is None:
                    value_last = self._last_settings[arg]
                    if isinstance(value_last, str):
                        value_last = value_last.lower()
                    out.append(value_last)
                else:
                    out.append(value)
        return tuple(out) if len(out) > 1 else out[0]
    
    # ----------------------------------------------------------------------------------------------
    
    def _set_last(self, **kwargs):
        for arg, value in kwargs.items():
            self._last_settings[arg] = value
        
    # ----------------------------------------------------------------------------------------------
        
    def _get_dist_mat(self, dist_mat_type, centroids=None, parc_resample=None,
                      n_proc=None, store=True, verbose=None, force_generate=False):
        """Distance matrix for null maps or CV. `centroids`/`parc_resample` (None = default
        False/2) choose how it is computed; a stored matrix is reused if it was computed with
        the same options. A precomputed matrix (from the parcellation or the user) is used as
        is, so asking for options then raises TypeError instead of silently ignoring them."""
        with _verbose_scope(self._verbose if verbose is None else verbose) as verbose:

            if dist_mat_type not in ["cv", "null_maps"]:
                lgr.critical_raise(f"dist_mat_type = '{dist_mat_type}' not defined",
                                   ValueError)
            requested = {k: v for k, v in (("centroids", centroids),
                                           ("parc_resample", parc_resample)) if v is not None}
            options = {"centroids": False, "parc_resample": 2} | requested

            dist_mat = self._parc_dist_mat.get(dist_mat_type)
            stored_options_all = self.__dict__.setdefault("_parc_dist_mat_options", {})
            generate_dist_mat = True
            if not force_generate and dist_mat is not None:
                stored_options = stored_options_all.get(dist_mat_type)
                if stored_options is None:  # precomputed
                    if requested:
                        lgr.critical_raise(
                            f"{sorted(requested)} would have no effect: the distance matrix is "
                            "precomputed (shipped with the parcellation, or given as "
                            "parcellation_dist_mat/dist_mat). To use a different one, compute "
                            "it with nispace.nulls.get_distance_matrix() and pass it as "
                            "dist_mat.", TypeError)
                    generate_dist_mat = False
                elif stored_options == options:
                    generate_dist_mat = False

            if generate_dist_mat and self._parc is None:
                lgr.critical_raise(
                    "Distance matrix computation requires a parcellation. "
                    "Provide one via NiSpace(parcellation=...).",
                    ValueError,
                )
            centroids, parc_resample = options["centroids"], options["parc_resample"]

            if generate_dist_mat:
                _ns_result = self._parc.get_null_space()
                # for combined parcellations get_null_space returns nested tuple — use sc (MNI) space
                null_space = _ns_result[1][0] if isinstance(_ns_result[0], tuple) else _ns_result[0]
                # ensure the null space is loaded and its derived attrs (hemi, idc, …) are computed
                self._parc._ensure_image_loaded(null_space)
                if null_space not in self._parc._hemi_dict:
                    self._parc._fit_space(null_space)
                dist_mat = get_distance_matrix(
                    parc=self._parc.get_image(null_space),
                    parc_space=null_space,
                    parc_hemi=self._parc.get_hemi(null_space),
                    parc_resample=parc_resample,
                    centroids=centroids,
                    surf_euclidean=True if dist_mat_type=="cv" else False,
                    n_proc=self._n_proc if not n_proc else n_proc,
                    verbose=verbose
                )
        
            if store and generate_dist_mat:
                self._parc_dist_mat[dist_mat_type] = dist_mat
                self._parc_dist_mat_options[dist_mat_type] = options

            return dist_mat
    
    # ----------------------------------------------------------------------------------------------
    