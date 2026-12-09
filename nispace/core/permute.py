import numpy as np
import pandas as pd
from ..utils.utils import tqdm

import logging
import re
lgr = logging.getLogger(__name__)
from ..nulls import generate_null_maps, _SPIN_METHODS, _parse_null_method
from ..stats.misc import null_to_p, zscore_df
from ..utils.utils import set_log
from .colocalize import _get_coloc_stats
from .constants import _P_TAILS
from .nullmaps import NullMaps


def _null_method_key(m):
    """Normalize null_method to a comparable string (handles str and tuple)."""
    if m is None:
        return ""
    if isinstance(m, tuple):
        return "+".join(str(x) for x in m)
    return str(m)


def _null_maps_n_perm(null_maps):
    """Number of permutations available in user-provided null maps (``NullMaps`` or
    ``{label: (n_perm, n_parcels)}`` dict); the minimum across labels for a dict."""
    if isinstance(null_maps, NullMaps):
        return null_maps.n_perm
    return min(np.shape(v)[0] for v in null_maps.values())


# permute(maps_*) keys that are not null-generation options (cache bookkeeping, inputs)
_MAPS_INTERNAL_KEYS = frozenset({"nispace_nulls", "use_existing", "null_maps", "null_method",
                                 "spin_mat", "parc_name", "memmap_path"})
# permute(maps_*) keys accepted besides the null method's own options (nulls._null_method_options)
_PERMUTE_MAPS_OPTIONS = frozenset({"use_existing", "spin_mat", "centroids", "parc_resample",
                                   "lr_mirror_dist_mat", "split_hemi"})
_NULL_GEN_DEFAULTS = {"centroids": False, "parc_resample": 2, "lr_mirror_dist_mat": False,
                      "split_hemi": None}


def _flat_maps_options(maps_options, kwargs):
    """permute()'s ``maps_options`` as a new dict, plus the deprecated flat ``maps_*`` and
    ``distmat_*`` keys popped from `kwargs` (NiSpace 0.1.0b3 and earlier; removed in 0.2.0)."""
    if maps_options is None:
        opts = {}
    elif isinstance(maps_options, dict):
        opts = dict(maps_options)
    else:
        lgr.critical_raise(f"maps_options must be a dict, not {type(maps_options).__name__}.",
                           TypeError)
    source = {k: "maps_options" for k in opts}
    for k in [k for k in kwargs if k.startswith(("maps_", "distmat_"))]:
        if k == "distmat_force_generate":
            lgr.critical_raise(
                "permute(distmat_force_generate=...) was removed in NiSpace 0.1.0: the distance "
                "matrix is recomputed when maps_options 'centroids' or 'parc_resample' differ "
                "from those it was computed with.", TypeError)
        key = k.split("_", 1)[1]
        if key in opts:
            lgr.critical_raise(f"permute() got the null-map option '{key}' twice ({source[key]} "
                               f"and '{k}'); pass it once, in maps_options.", TypeError)
        lgr.warning(f"permute({k}=...) is deprecated since NiSpace 0.1.0 and will be removed in "
                    f"NiSpace 0.2.0; use maps_options={{'{key}': ...}}.")
        opts[key] = kwargs.pop(k)
        source[key] = f"'{k}'"
    return opts


def _null_options(maps_kwargs):
    """The options that shape generated null maps (stored on NullMaps.null_options)."""
    return _NULL_GEN_DEFAULTS | {k: v for k, v in maps_kwargs.items()
                                 if k not in _MAPS_INTERNAL_KEYS}


def _null_options_key(options):
    """Comparable form of null-map generation options (None: unknown)."""
    if options is None:
        return None
    return tuple(sorted((k, repr(v)) for k, v in options.items()))


def _null_maps_cache_hit(data_obs, nispace_nulls, null_maps=None, use_existing=True,
                         n_perm=1000, null_method="moran", permute_which=None,
                         dtype=np.float32, null_options=None):
    """
    Resolve whether a usable ``NullMaps`` (custom-provided, via ``null_maps=``, or cached on
    ``nispace_nulls["maps_null"]``) already covers this generation request -- same labels
    (subset of ``data_obs.index``), ``n_perm``, ``null_method``, and ``permute_which`` side.

    Returns the validated/subsetted/dtype-cast ``NullMaps`` on a hit, or ``None`` if fresh
    generation is required. Pure predicate, extracted unchanged from ``_get_null_maps``'s
    original inline cache-check logic so the same check can also be reused by ``permute()``'s
    map-batching decision (a genuine full cache hit always wins over batched generation).
    """
    # case null maps given
    _custom = False
    null_method_stored = None
    if null_maps is not None:
        if isinstance(null_maps, dict):
            lgr.info("Wrapping provided dict null maps into NullMaps.")
            null_maps = NullMaps.from_dict(null_maps)
        elif not isinstance(null_maps, NullMaps):
            lgr.warning("Provided null maps are not a dict or NullMaps. Will re-generate.")
            null_maps = None
        if null_maps is not None:
            lgr.info("Using provided null maps.")
            _custom = True
            # Provided null maps must never be silently replaced by generated ones (the
            # user would believe e.g. coordinate-based NiMARE nulls were used) -- raise on
            # mismatches instead of falling through to the cache path's re-generation.
            missing = [x for x in data_obs.index if x not in null_maps]
            if missing and len(null_maps) == 1 and len(data_obs.index) == 1:
                lgr.info(
                    f"Provided null maps are labeled '{null_maps.labels[0]}', data map is "
                    f"labeled '{data_obs.index[0]}'. Using them for this single map."
                )
                null_maps = NullMaps(
                    null_maps.data, labels=[data_obs.index[0]],
                    null_method=null_maps.null_method, null_type=null_maps.null_type,
                    null_which=null_maps.null_which,
                )
            elif missing:
                raise ValueError(
                    f"Provided null maps lack {len(missing)} map label(s): {missing[:5]}"
                    f"{' ...' if len(missing) > 5 else ''}. Available: {null_maps.labels[:5]}"
                    f"{' ...' if len(null_maps) > 5 else ''}. Keys of the null-map dict "
                    "must match the labels of the permuted data."
                )
            if null_maps.n_perm < n_perm:
                raise ValueError(
                    f"Provided null maps have {null_maps.n_perm} permutations but "
                    f"n_perm={n_perm} was requested. Lower n_perm (or leave it at None to "
                    "use all provided null maps) or provide more null maps."
                )
            elif null_maps.n_perm > n_perm:
                lgr.info(f"Using the first {n_perm} of {null_maps.n_perm} provided null maps.")
                null_maps = NullMaps(
                    null_maps.data[:, :n_perm, :], labels=null_maps.labels,
                    null_method=null_maps.null_method, null_type=null_maps.null_type,
                    null_which=null_maps.null_which,
                )

    # case null maps not given but existing
    elif null_maps is None and use_existing:
        try:
            null_maps = nispace_nulls.get("maps_null")
            if null_maps is not None:
                null_method_stored = null_maps.null_method
                lgr.info("Found existing null maps.")
        except Exception:
            lgr.info("No null maps found.")

    # check existing null maps
    if null_maps is not None:
        if not all(x in null_maps for x in data_obs.index):
            missing = [x for x in data_obs.index if x not in null_maps]
            lgr.warning(f"{len(missing)} map(s) missing from null map cache. Will re-generate.")
            null_maps = None
        elif null_maps.n_perm < n_perm:
            lgr.warning(f"Number of null maps ({null_maps.n_perm}) < n_perm ({n_perm}). Will re-generate.")
            null_maps = None
        elif not _custom and _null_method_key(null_method_stored) != _null_method_key(null_method):
            lgr.warning("Null method changed. Will re-generate.")
            null_maps = None
        elif (not _custom and getattr(null_maps, "null_options", None) is not None
              and _null_options_key(null_maps.null_options) != _null_options_key(null_options)):
            # options unknown (None: provided null maps, pre-0.1.0 pickles) -> not compared
            lgr.warning("Null-map generation options changed. Will re-generate.")
            null_maps = None
        elif (not _custom and permute_which is not None
              and null_maps.null_which is not None
              and null_maps.null_which != permute_which):
            lgr.warning(
                f"Cached null maps are for '{null_maps.null_which}', "
                f"need '{permute_which}'. Will re-generate."
            )
            null_maps = None
        else:
            # subset() trims superset cache to exactly the active labels — correctness fix:
            # without this, perm_list() returns (n_cache_maps, n_parcels) while _X_obs_arr
            # is (n_active_maps, n_parcels) → silent shape mismatch in colocalization.
            needed = list(data_obs.index)
            if null_maps.labels != needed:
                null_maps = null_maps.subset(needed)

    # datatype
    if null_maps is not None:
        if null_maps.dtype != np.dtype(dtype):
            null_maps = null_maps.astype(dtype)

    return null_maps


def _get_null_maps(data_obs, nispace_nulls, null_maps=None, use_existing=True, standardize=True,
                   n_perm=1000, null_method="moran",
                   dist_mat=None, spin_mat=None, parc=None, centroids=False, parc_resample=2,
                   lr_mirror_dist_mat=False, split_hemi=None,
                   parc_name=None,
                   memmap_path=None,
                   permute_which=None,
                   warn_large_nullmaps=True,
                   seed=None, n_proc=-1, dtype=np.float32, verbose=True, **kwargs):

    null_options = _null_options(dict(centroids=centroids, parc_resample=parc_resample,
                                      lr_mirror_dist_mat=lr_mirror_dist_mat,
                                      split_hemi=split_hemi, **kwargs))
    null_maps = _null_maps_cache_hit(
        data_obs, nispace_nulls, null_maps=null_maps, use_existing=use_existing,
        n_perm=n_perm, null_method=null_method, permute_which=permute_which, dtype=dtype,
        null_options=null_options,
    )

    # case null maps not given & not existing
    if null_maps is None:
        lgr.info(f"Generating null maps (n = {n_perm}, null_method = '{_null_method_key(null_method)}').")

        # resolve the cx component for method-type checks
        _cx_method, _sc_method = _parse_null_method(null_method)

        # for non-combined parcellations, collapse a tuple method to the relevant side
        if _sc_method is not None and not (parc is not None and parc._is_combined):
            _parc_level = parc._level if parc is not None else None
            null_method = _sc_method if _parc_level == "subcortex" else _cx_method
            lgr.info(
                f"Collapsing split null method ('{_cx_method}', '{_sc_method}') → '{null_method}' "
                f"for non-combined parcellation (level='{_parc_level}')."
            )
            _cx_method, _sc_method = _parse_null_method(null_method)

        if parc is not None:
            idc_lh     = parc._idc_byhemi["L"]
            idc_rh     = parc._idc_byhemi["R"]
            parc_img   = parc._image_obj
            parc_space_ = parc._space
            parc_hemi_  = parc._hemi
            parc_sym    = parc._symmetric
        else:
            idc_lh = idc_rh = None
            parc_img = parc_space_ = parc_hemi_ = None
            parc_sym = False

        # sc indices and component dist_mats for split methods
        parc_idc_sc = parc.get_sc_idc() if parc is not None else None
        # for combined parcellations: lazy-load component dist_mats to avoid computing full combined one
        _sc_dist_mat, _sc_dist_mat_space = (
            parc.get_sc_dist_mat() if parc is not None and parc._is_combined else (None, None)
        )
        _cx_dist_mat, _cx_dist_mat_space = (
            parc.get_cx_dist_mat() if parc is not None and parc._is_combined else (None, None)
        )

        # for spin cx methods: resolve surface image and cached spin matrix
        if _cx_method in _SPIN_METHODS:
            if parc is not None and parc._is_combined and _sc_method is None:
                lgr.critical_raise(
                    f"Spin method '{_cx_method}' cannot be used as a single null method for "
                    f"combined (cx+sc) parcellation '{parc._name}': subcortex parcels would not "
                    f"be randomised, invalidating the null distribution.\n"
                    f"Use a tuple instead, e.g. null_method=('{_cx_method}', 'moran').",
                    ValueError,
                )
            if parc is not None:
                # get surface image (may differ from the active MNI image for MNI-primary parcs)
                surf_img, surf_spin_mat, surf_space = parc.get_surface_for_spins()
                if surf_img is not None:
                    parc_img     = surf_img
                    parc_space_  = surf_space
                    parc_hemi_   = ("L", "R")
                    # for combined parcellations use cx-only hemisphere indices
                    if parc._is_combined and parc._cx_idc_lh is not None:
                        idc_lh = parc._cx_idc_lh
                        idc_rh = parc._cx_idc_rh
                    if spin_mat is None and surf_spin_mat is not None:
                        spin_mat = surf_spin_mat
                else:
                    lgr.warning(
                        f"Spin method '{_cx_method}' requested but no surface data found for "
                        f"parcellation '{parc._name}'. Falling back to 'moran'."
                    )
                    # fall back: for split method replace cx; for single replace whole
                    if _sc_method is not None:
                        null_method = ("moran", _sc_method)
                    else:
                        null_method = "moran"
                    _cx_method = "moran"

        # null data for all maps
        null_maps, result_mat = generate_null_maps(
            method=null_method,
            data=data_obs,
            parcellation=parc_img,
            parc_space=parc_space_,
            parc_hemi=parc_hemi_,
            parc_symmetric=parc_sym,
            parc_resample=parc_resample,
            n_nulls=n_perm,
            centroids=centroids,
            dist_mat=dist_mat,
            spin_mat=spin_mat,
            parc_idc_lh=idc_lh,
            parc_idc_rh=idc_rh,
            parc_idc_sc=parc_idc_sc,
            dist_mat_sc=_sc_dist_mat,
            parc_space_sc=_sc_dist_mat_space,
            dist_mat_cx=_cx_dist_mat,
            parc_space_cx=_cx_dist_mat_space,
            lr_mirror_dist_mat=lr_mirror_dist_mat,
            split_hemi=split_hemi,
            parc_name=parc_name,
            dtype=dtype,
            n_proc=n_proc,
            seed=seed,
            verbose=verbose,
            warn_large_nullmaps=warn_large_nullmaps and memmap_path is None,
            **kwargs
        )

        null_maps.null_options = null_options
        # return spin mat explicitly so the caller can promote it to _parc_spin_mat
        new_spin_mat = result_mat if _cx_method in _SPIN_METHODS else None
    else:
        new_spin_mat = None

    # standardize (spatial null maps only; group null maps are not z-scored)
    if standardize:
        lgr.info("Z-standardizing null maps.")
        null_maps = null_maps.standardize()

    # memmap after standardize so the cached NullMaps (standardized) lives on disk
    if memmap_path is not None:
        null_maps.to_memmap(memmap_path)

    return null_maps, new_spin_mat


# ── map-batched null-map generation (memory-bounded fast path) ────────────────────────────
#
# Generating null maps for ALL rows of a large X/Y (e.g. a full-transcriptome ~12000-gene
# matrix) at once materializes a (n_maps, n_perm, n_parcels) array that can reach tens of GB
# and OOM on a normal machine (nulls.py's Parallel-collect-then-np.stack pattern briefly
# doubles that). For colocalization methods that consume permuted rows independently (every
# method when the Y side is permuted; univariate methods -- pearson/spearman/etc. -- when the
# X side is permuted), the null maps never need to exist for more than one map-batch at a
# time: generate a batch, reduce it to the final colocalization statistic, discard, repeat.
# See NiSpace.permute()'s new fast-path branches (api.py) for where this is consumed.

_MAPS_BATCH_TARGET_BYTES = 2_000_000_000  # ~2 GB working-set ceiling per batch (pre-doubling)
_MAPS_BATCH_MIN_ROWS = 50                 # floor: avoid pathologically tiny batches


def _resolve_maps_batch_size(n_data, n_perm, n_parcels, dtype, requested):
    """
    Resolve ``maps_batch_size`` into a concrete map-batch size, or ``None`` (disabled).

    Parameters
    ----------
    n_data : int
        Number of rows (maps) that would be permuted.
    n_perm, n_parcels : int
        Only used for the adaptive (``requested=None``) case.
    dtype : dtype-like
    requested : None, int, False, or 0
        ``None`` -> adaptive, sized from a target per-batch memory ceiling.
        Positive ``int`` -> used directly (clipped to ``n_data``).
        ``False`` or ``0`` -> batching disabled (hard opt-out).

    Returns
    -------
    int or None
        Resolved batch size (always ``<= n_data``), or ``None`` if batching is disabled.
        The caller decides whether to actually batch by checking ``n_data > result`` --
        a resolved size equal to ``n_data`` (e.g. when ``n_data`` is small) means "one
        batch covering everything," i.e. a no-op relative to the unbatched path.
    """
    if requested is False or requested == 0:
        return None
    if requested is not None:
        return max(1, min(int(requested), n_data))
    itemsize = np.dtype(dtype).itemsize
    denom = max(1, n_perm * n_parcels * itemsize * 2)  # *2: Parallel-list + np.stack overlap
    target_rows = max(_MAPS_BATCH_MIN_ROWS, _MAPS_BATCH_TARGET_BYTES // denom)
    return min(n_data, int(target_rows))


def _iter_null_map_batches(data_obs, batch_size, seed_base, nispace_nulls, standardize,
                           n_perm, dist_mat, parc, permute_which, dtype, n_proc, verbose,
                           **maps_kwargs):
    """
    Yield ``(row_start, row_end, batch_null_maps)`` for successive contiguous row-ranges of
    ``data_obs``, each generated via :func:`_get_null_maps` with a per-batch seed offset.

    Seeding invariant (critical for bit-identical output vs. the unbatched path): row ``i``
    of a single unbatched ``generate_null_maps(seed=seed_base, ...)`` call is internally
    seeded ``seed_base + i`` (nulls.py). Calling ``_get_null_maps`` here with
    ``seed=seed_base + row_start`` per batch reproduces that exactly -- local row 0 of a
    batch starting at global row ``row_start`` receives ``seed_base + row_start + 0``,
    identical to what row ``row_start`` would receive from one unbatched call.
    ``seed_base`` must already be a concrete int (not ``None``) -- resolve it once, before
    iterating, exactly as ``generate_null_maps`` itself resolves a ``None`` seed once via
    ``np.random.randint`` -- never let this generator or ``_get_null_maps`` re-resolve it
    per batch, which would silently decorrelate batches from the unbatched reference.

    Caching is intentionally bypassed for every batch (``use_existing=False, null_maps=None``)
    -- each batch is generated fresh and never cached on ``nispace_nulls``; the whole point
    of batching is to avoid ever holding a full-size ``NullMaps`` in memory.

    Each batch's ``NullMaps`` is built with ``warn_large_nullmaps=False``: the per-batch array
    is deliberately kept small by ``batch_size``, so the generic ">1GB, consider memmap_path"
    warning would otherwise fire on every single batch -- noisy, and actively wrong advice
    here, since batching and memmap are alternative (not complementary) memory strategies.
    """
    n_data = data_obs.shape[0]
    row_start = 0
    while row_start < n_data:
        row_end = min(row_start + batch_size, n_data)
        batch_df = data_obs.iloc[row_start:row_end]
        batch_null_maps, _ = _get_null_maps(
            data_obs=batch_df, nispace_nulls=nispace_nulls, null_maps=None, use_existing=False,
            standardize=standardize, n_perm=n_perm, dist_mat=dist_mat, parc=parc,
            permute_which=permute_which, seed=seed_base + row_start, n_proc=n_proc,
            dtype=dtype, verbose=verbose, warn_large_nullmaps=False, **maps_kwargs,
        )
        yield row_start, row_end, batch_null_maps
        row_start = row_end


def _report_p_floor(stat, at_floor, k_floor, n_perm, alpha=0.05):
    """Log p-values at the permutation floor k/(n_perm + 1): they are upper bounds.

    Warns if the floor is too coarse for a family-wise correction across the X columns
    (floor * n_X > alpha, i.e. even Bonferroni can't reach alpha at the floor), else info.
    """
    n_at = int(at_floor.sum())
    if n_at == 0:
        return
    floor = k_floor / (n_perm + 1)
    m = at_floor.shape[1]
    msg = (f"{n_at} of {at_floor.size} '{stat}' p-values are at the permutation floor "
           f"({floor:.2g}): no permutation was as extreme as the observed value, so report "
           f"them as upper bounds (p <= {floor:.2g}).")
    if floor * m > alpha:
        n_needed = int(np.ceil(k_floor * m / alpha))
        lgr.warning(f"{msg} With {m} tests per row, the floor exceeds alpha/m = "
                    f"{alpha / m:.2g} (alpha = {alpha}): corrected p-values are limited by "
                    f"n_perm = {n_perm}, not by the data. Increase n_perm to at least "
                    f"~{n_needed}.")
    else:
        lgr.info(msg)


def _get_exact_p_values(method, colocs_obs, colocs_null,
                        xsea_aggr=None, p_tails=None, 
                        verbose=True, dtype=np.float32):
    verbose = set_log(lgr, verbose)
    
    ## get list of the current method's results types
    stats = _get_coloc_stats(method, permuted_only=True)
    if method == "mlr":
        if "individual" not in colocs_obs.keys():
            stats.remove("individual")
        
    ## define p tails
    # defaults
    p_tails_default = _P_TAILS[method]
    if xsea_aggr is not None:
        if "abs" in xsea_aggr:
            p_tails_default = {k: "upper" for k in p_tails_default.keys()}
    if p_tails is None:
        p_tails = p_tails_default
    # if provided check validity
    else:
        # if there's only one stat for method, p_tails can be a string else must be dict
        if isinstance(p_tails, str):
            if len(p_tails_default) == 1:
                p_tails = {stats[0]: p_tails}
            else:
                lgr.critical_raise(f"'p_tails' can only be a string if the method has one "
                                   f"outcome stat; '{method}' has {stats}: pass a dict with one "
                                   f"entry per stat.", ValueError)
        # check if dict with one entry for each result type
        elif isinstance(p_tails, dict):
            missing = [stat for stat in stats if stat not in p_tails]
            if missing:
                lgr.critical_raise(f"The 'p_tails' dict must contain one entry for each stat "
                                   f"({stats}); missing: {missing}.", ValueError)
        # wrong type
        else:
            lgr.critical_raise(f"'p_tails' must be of type dict or string, not "
                               f"{type(p_tails)}.", TypeError)
        # check if only contains valid entries
        tails = set(p_tails.values())
        if any([tail not in ["two", "upper", "lower"] for tail in tails]):
            lgr.critical_raise(f"Provided 'p_tails' values can only be one of ['two', 'upper', "
                               f"'lower'], you provided: {tails}!", ValueError)
        
    # calculate exact p values
    lgr.info(f"Calculating exact p-values (tails = {p_tails}).")
    # iterate results metrics
    p_data = dict()
    for stat in stats:
        p = np.zeros(colocs_obs[stat].shape, dtype=dtype)
        at_floor = np.zeros(p.shape, dtype=bool)
        k_floor = 2.0 if p_tails[stat] == "two" else 1.0
        # iterate predictors (columns)
        for x in range(p.shape[1]):
            # iterate targets (rows)
            for y in range(p.shape[0]):
                obs = colocs_obs[stat][y, x]
                null = np.array([colocs_null[i][stat][y, x] for i in range(len(colocs_null))],
                                dtype=float)
                p_xy = null_to_p(obs, null, tail=p_tails[stat])
                p[y, x] = p_xy
                # no permutation as extreme as the observed value: smallest attainable p
                at_floor[y, x] = p_xy <= k_floor / (np.sum(~np.isnan(null)) + 1) * (1 + 1e-9)
        p_data[stat] = p
        _report_p_floor(stat, at_floor, k_floor, len(colocs_null))

    # return (also expose resolved p_tails for storage by caller)
    return p_data, p_tails


_MC_METHOD_ALIASES = {
    # shorthand
    "fdr": "fdr_bh",
    "bonf": "bonferroni",
    # stripped variants of multi-word statsmodels methods (underscore/dash removed)
    "fdrbh": "fdr_bh",
    "fdrby": "fdr_by",
    "fdrtsbh": "fdr_tsbh",
    "fdrtsbky": "fdr_tsbky",
    "holmsidak": "holm-sidak",
    "simeshochberg": "simes-hochberg",
    # empirical methods — case-insensitive aliases
    "meff": "meff_galwey",
    "meff_galwey": "meff_galwey",
    "meffgalwey": "meff_galwey",
    "meff_liji": "meff_li_ji",
    "meffliji": "meff_li_ji",
    "meff_li_ji": "meff_li_ji",
    "maxt": "maxT",
    "maxT": "maxT",
    "step_maxt": "step_maxT",
    "stepmaxt": "step_maxT",
    "step_maxT": "step_maxT",
    "minp": "minP",
    "min_p": "minP",
    "minP": "minP",
    "step_minp": "step_minP",
    "stepminp": "step_minP",
    "step_minP": "step_minP",
}

# empirical methods handled internally — NOT passed to statsmodels
_EMPIRICAL_MC_METHODS = {"meff_galwey", "meff_li_ji", "maxT", "step_maxT", "minP", "step_minP"}

# maxT/step_maxT compare raw statistics across the tests of a family; correct_p() warns
# when the widest test null is more than this many times wider than the narrowest
# (the narrowest-null tests then become effectively unrejectable -- use minP/step_minP).
# Calibrated on real data (q95-q50 width ratio, spatial null on Y): XSEA collections with
# heterogeneous set sizes 3.2-14 (Siletti/PsychEncode/SynGO); mild, not worth a warning:
# single PET maps 2.2-2.6, XSEA with few similar-sized sets (CorticalLayers) 2.0-3.0;
# single maps can exceed it too (random mRNA genes 5.0, cortexfeatures 3.6)
_MAXT_SCALE_RATIO_WARN = 3.0

# kminP: single-step k-min-P (generalized FWER); the number of tolerated false positives
# is part of the method string, "kminP" == "kminP(1)", canonical form always with count
_KMINP_RE = re.compile(r"^k_?min_?p(?:\((\d+)\))?$", re.IGNORECASE)


def _parse_kminp(mc_method):
    """n_false of a kminP method string ("kminP", "kminp(2)", ...), else None."""
    if not isinstance(mc_method, str):
        return None
    match = _KMINP_RE.match(re.sub(r"\s", "", mc_method))
    if match is None:
        return None
    return int(match.group(1)) if match.group(1) is not None else 1


def _is_empirical_mc(mc_method):
    """Whether the (canonical) mc_method is computed by NiSpace, not statsmodels."""
    return mc_method in _EMPIRICAL_MC_METHODS or _parse_kminp(mc_method) is not None


def _get_correct_mc_method(mc_method):
    n_false = _parse_kminp(mc_method)
    if n_false is not None:
        return f"kminP({n_false})"
    return _MC_METHOD_ALIASES.get(mc_method, mc_method)


# ── permutation mode settings: pooled_p is forced by mode, not a free choice ──────
# "groups" answers one fixed research question (group-level difference), so
# pooled_p can't meaningfully vary within it -- per-row nulls under group-label
# permutation are either degenerate (dependent-groups transforms -- each row's null is just
# ±the observed value) or, for independent-groups multi-row transforms, don't carry
# subject-specific information the way a per-subject label suggests (an attempt to
# build a genuine per-subject mode via reference-pool resampling was tried and
# abandoned -- see memory "reference_permutation_abandoned").
_PERMUTE_MODE_SPECS = {
    "groups": {"pooled_p_forced": "mean"},
}

def _resolve_permute_mode_settings(what, pooled_p_requested):
    """
    Resolve pooled_p for what="groups" against the fixed research question it
    answers (group-level difference -- always pooled). Returns (pooled_p_resolved,
    warning_or_None). Returns (pooled_p_requested, None) unchanged if "groups" is
    not active (e.g. "maps"/"sets"/"pairs", where pooled_p remains a free,
    meaningful choice).
    """
    if "groups" in what:
        forced = _PERMUTE_MODE_SPECS["groups"]["pooled_p_forced"]
        if pooled_p_requested not in ("auto", forced):
            warning = (
                f"pooled_p={pooled_p_requested!r} is not valid for what='groups' "
                f"(always pooled -- an aggregate question). Falling back to "
                f"pooled_p={forced!r}."
            )
            return forced, warning
        return forced, None
    return pooled_p_requested, None


# ── permutation combination validity ──────────────────────────────────────────────
_PERMUTE_ALLOWED_COMBOS = {
    frozenset({"maps"}):           {},
    frozenset({"groups"}):         {"perm_info": "Y groups"},
    frozenset({"sets"}):           {"perm_info": "X sets"},
    frozenset({"pairs"}):          {"perm_info": "Y–X matched pairs (SPICE)"},
    frozenset({"groups", "maps"}): {"perm_info": "X maps and Y groups", "maps_which": ["X"]},
    frozenset({"maps", "sets"}):   {"perm_info": "X sets and Y maps", "maps_which": ["Y"]},
    frozenset({"groups", "sets"}): {"perm_info": "X sets and Y groups"},
}
# known 3-way overflow combinations that fall back to a 2-way combo, with a warning,
# rather than being rejected outright
_PERMUTE_COMBO_FALLBACKS = {
    frozenset({"groups", "maps", "sets"}): frozenset({"groups", "sets"}),
}

def _resolve_permute_combo(what, maps_which):
    """
    Validate and resolve a `what` combination against _PERMUTE_ALLOWED_COMBOS,
    applying _PERMUTE_COMBO_FALLBACKS (with a warning) for the known 3-way overflow
    cases, and forcing maps_which where a combo requires it (with a warning if the
    caller asked for something else).

    Returns (what, perm_info, maps_which, warnings), where `warnings` is a list of
    zero or more message strings the caller should log via lgr.warning().
    Raises ValueError (listing the valid combinations) if `what` matches neither an
    allowed combo nor a fallback.
    """
    warnings = []
    key = frozenset(what)
    if key not in _PERMUTE_ALLOWED_COMBOS:
        if key in _PERMUTE_COMBO_FALLBACKS:
            fallback = _PERMUTE_COMBO_FALLBACKS[key]
            warnings.append(
                f"Cannot perform simultaneous permutation of {sorted(key)}. "
                f"Will run permutation of {sorted(fallback)} instead."
            )
            what, key = sorted(fallback), fallback
        else:
            valid = [sorted(k) for k in _PERMUTE_ALLOWED_COMBOS]
            raise ValueError(f"'what' = {sorted(key)} not defined! Valid combinations: {valid}")

    spec = _PERMUTE_ALLOWED_COMBOS[key]
    if "maps_which" in spec:
        forced = spec["maps_which"]
        if maps_which != forced:
            other = sorted(key - {"maps"})[0]
            warnings.append(
                f"'maps_which'={maps_which} not allowed in combination with {other} "
                f"permutation. Setting 'maps_which'={forced}."
            )
        maps_which = forced

    perm_info = spec.get("perm_info") or f"{'&'.join(maps_which)} maps"
    return what, perm_info, maps_which, warnings