import numpy as np
import pandas as pd
from nilearn.plotting import plot_design_matrix
import matplotlib.pyplot as plt

import logging
lgr = logging.getLogger(__name__)
import contextlib
import contextvars
import inspect
from . import NiSpace
from .utils.utils import set_log, _restore_log_level, _resolve_renamed, _check_kwargs
from .core.constants import _PARC_DEFAULT
from .core.colocalize import _check_coloc_method, _coloc_options
from .datasets import fetch_reference, fetch_collection, reference_lib, _check_parcellation
from .io import parcellate_data


# ── step option dicts (#46) ───────────────────────────────────────────────────────────────────
# A workflow runs NiSpace steps; each step takes a `<step>_kwargs` dict. One place per option:
# a dict key that duplicates an explicit workflow parameter, or that the workflow sets itself,
# raises, as does a dict for a step that will not run. All dicts are checked before any data are
# fetched. Wrapper workflows (xsea, nimare_*) check the user's dicts and then call the inner
# workflow inside _steps_checked(), so their own defaults pass.

_STEPS_CHECKED = contextvars.ContextVar("nispace_workflow_steps_checked", default=False)


@contextlib.contextmanager
def _steps_checked():
    token = _STEPS_CHECKED.set(True)
    try:
        yield
    finally:
        _STEPS_CHECKED.reset(token)


def _params(fun):
    return {n for n, p in inspect.signature(fun).parameters.items()
            if n != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}


# keys of each step that duplicate a workflow parameter (value: its name) or that the workflow
# sets itself (value: None), for every workflow that runs the step
_RESERVED_BASE = {
    "fetch_x_kwargs": {"dataset": "x", "collection": "x_collection",
                       "parcellation": "parcellation", "hemi": "parcellation_hemi",
                       "verbose": "verbose"},
    "init_kwargs": {"x": "x", "y": "y", "z": "z", "standardize": "standardize",
                    "parcellation": "parcellation", "parcellation_labels": "parcellation_labels",
                    "parcellation_hemi": "parcellation_hemi",
                    "parcellation_space": "parcellation_space", "data_space": "data_space",
                    "n_proc": "n_proc", "seed": "seed", "verbose": "verbose"},
    "clean_y_kwargs": {"n_proc": "n_proc", "verbose": "verbose"},
    "transform_y_kwargs": {"verbose": "verbose"},
    "colocalize_kwargs": {"method": "colocalization_method", "n_proc": "n_proc",
                          "seed": "seed", "verbose": "verbose", "store": None},
    "permute_kwargs": {"what": None, "method": "colocalization_method", "n_perm": "n_perm",
                       "seed": "seed", "n_proc": "n_proc", "verbose": "verbose",
                       "pooled_p": "pooled_p", "store": None, "force_dict": None},
    "correct_p_kwargs": {"mc_method": "mc_method", "verbose": "verbose", "store": None},
    "plot_kwargs": {"method": "colocalization_method", "permute_what": None,
                    "verbose": "verbose"},
    "correlate_kwargs": {"method": "method", "n_perm": "n_perm", "seed": "seed",
                         "verbose": "verbose", "store": None},
}

_STEP_FUNCTIONS = {
    "fetch_x_kwargs": fetch_reference, "init_kwargs": NiSpace.__init__,
    "fit_kwargs": parcellate_data, "clean_y_kwargs": NiSpace.clean_y,
    "transform_y_kwargs": NiSpace.transform_y, "colocalize_kwargs": NiSpace.colocalize,
    "permute_kwargs": NiSpace.permute, "correct_p_kwargs": NiSpace.correct_p,
    "plot_kwargs": NiSpace.plot, "correlate_kwargs": NiSpace.correlate_within_region,
}


def _check_step_kwargs(workflow, steps, reserved=None, unused=None, methods=()):
    """Check a workflow's step dicts before it runs (see the section comment above).

    `steps` maps dict names to the user's dicts; `reserved` adds workflow-specific reserved keys
    per step ({step: {key: param or None}}); `unused` gives, per step, the reason why the step
    will not run (None: it runs); `methods` are the colocalization methods (colocalize_kwargs
    must suit each)."""
    if _STEPS_CHECKED.get():
        return
    reserved, unused = reserved or {}, unused or {}
    for name, d in steps.items():
        if not d:
            continue
        if unused.get(name):
            lgr.critical_raise(f"{workflow}(): {name} would have no effect: {unused[name]}.",
                               TypeError)
        res = _RESERVED_BASE.get(name, {}) | reserved.get(name, {})
        for k in d:
            if k in res:
                if res[k] is None:
                    lgr.critical_raise(f"{workflow}(): {name}['{k}'] is set by the workflow and "
                                       "cannot be changed.", TypeError)
                lgr.critical_raise(f"{workflow}(): {name}['{k}'] duplicates the workflow "
                                   f"parameter '{res[k]}'; pass {res[k]}=... instead.", TypeError)
        allowed = _params(_STEP_FUNCTIONS[name])
        hint = None
        if name == "colocalize_kwargs":
            # each method's own options (colocalize() runs once per method with this dict)
            opts = [_coloc_options(m) for m in methods]
            allowed |= set.intersection(*opts) if opts else set()
        elif name == "permute_kwargs":
            # deprecated flat null-map options (permute() warns, until 0.2.0)
            allowed |= {k for k in d if k.startswith(("maps_", "distmat_"))} | {"groups_paired"}
            hint = "Colocalization options go in colocalize_kwargs."
        _check_kwargs(lgr, d, allowed - set(res), f"{workflow}({name}=...)", hint=hint)


def _base_unused(x, nispace_object):
    """Why fetch_x_kwargs/init_kwargs/fit_kwargs would have no effect (None: they are used)."""
    given = "nispace_object is given"
    fitted = isinstance(nispace_object, NiSpace) and nispace_object._check_fit(raise_error=False)
    return {
        "fetch_x_kwargs": given if nispace_object is not None else
                          (None if isinstance(x, str) and x.lower() in reference_lib
                           else "x is not the name of a reference dataset"),
        "init_kwargs": given if nispace_object is not None else None,
        "fit_kwargs": "the nispace_object is already fitted" if fitted else None,
    }


def _check_object_inputs(workflow, nispace_object, **inputs):
    """With a nispace_object, its data are used: data inputs given as well raise TypeError."""
    if _STEPS_CHECKED.get() or nispace_object is None:
        return
    given = [k for k, v in inputs.items() if v is not None]
    if given:
        lgr.critical_raise(
            f"{workflow}(): {', '.join(given)} would have no effect: the data of the given "
            f"nispace_object are used. Pass either nispace_object or the data, e.g. "
            f"{given[0]}=None.", TypeError)


def _merge_reserved(base, extra):
    return {k: base.get(k, {}) | (extra or {}).get(k, {}) for k in set(base) | set(extra or {})}


def _check_colocalization_steps(workflow, x, nispace_object, y_covariates, n_perm, plot,
                                methods, dicts, reserved=None):
    """Step-dict check of colocalization() and the workflows built on it."""
    if isinstance(methods, str):
        methods = [methods]
    _check_step_kwargs(
        workflow, dicts,
        reserved=_merge_reserved({"init_kwargs": {"binary_y": "binary_y"},
                                  "clean_y_kwargs": {"covariates_between": "y_covariates"},
                                  "permute_kwargs": {"memmap_path": "memmap_path"}}, reserved),
        unused=_base_unused(x, nispace_object) | {
            "clean_y_kwargs": None if y_covariates is not None else "y_covariates is None",
            "permute_kwargs": None if n_perm else f"n_perm={n_perm}",
            "correct_p_kwargs": None if n_perm else f"n_perm={n_perm}",
            "plot_kwargs": None if plot else "plot=False"},
        methods=methods)


def _check_group_steps(workflow, x, nispace_object, design, dependent, n_perm, plot, methods,
                       dicts, reserved=None):
    """Step-dict check of group_colocalization() and group_xsea()."""
    if isinstance(methods, str):
        methods = [methods]
    # covariates = design columns beyond groups (and subjects)
    n_cols = 1 if np.ndim(design) == 1 else (np.shape(design)[1] if np.ndim(design) == 2 else 0)
    by_comparison = {"Y_transform": "comparison_method"}
    _check_step_kwargs(
        workflow, dicts,
        reserved=_merge_reserved({
            "clean_y_kwargs": {"covariates_between": "design", "protect": "design",
                               "plot_design_between": "plot_design_between"},
            "transform_y_kwargs": {"transform": "comparison_method", "groups": "design",
                                   "subjects": "design"},
            "colocalize_kwargs": by_comparison,
            # group-label permutation always pools across Y maps (pooled_p="mean")
            "permute_kwargs": by_comparison | {"groups_dependent": "dependent",
                                               "groups_paired": "dependent",
                                               "memmap_path": "memmap_path",
                                               "pooled_p": None},
            "plot_kwargs": by_comparison}, reserved),
        unused=_base_unused(x, nispace_object) | {
            "clean_y_kwargs": None if n_cols > (2 if dependent else 1)
                              else "design has no covariate columns",
            "permute_kwargs": None if n_perm else f"n_perm={n_perm}",
            "correct_p_kwargs": None if n_perm else f"n_perm={n_perm}",
            "plot_kwargs": None if plot else "plot=False"},
        methods=methods)


# XSEA: set-level options are workflow parameters
_XSEA_RESERVED = {"colocalize_kwargs": {"xsea": None,
                                        "xsea_aggregation_method": "xsea_aggregation_method"},
                  "permute_kwargs": {"xsea": None}}




def _workflow_base(x, y, z, x_collection, #x_load_nulls,
                   space,
                   data_space,
                   parcellation_space,
                   parcellation, parcellation_labels,
                   parcellation_hemi,
                   standardize,
                   colocalization_method,
                   n_proc, verbose,
                   nispace_object,
                   fetch_x_kwargs,
                   init_kwargs,
                   fit_kwargs,
                   xsea=False,
                   seed=None,
                   ):
    """Base workflow for colocalization, group comparison, and GSEA.
    Will load X data, initialize NiSpace object. If `xsea`, collection sets with
    a single map are dropped by default (set-level aggregation needs >= 2 maps)."""
    
    status = {fun: False for fun in ["init", "fit"]}
    null_maps = None

    # check colocalization method
    if isinstance(colocalization_method, (list, tuple)):
       for method in colocalization_method:
           _check_coloc_method(method)
    else:
        raise lgr.critical_raise("'colocalization_method' must be a string or a list of strings!",
                                 TypeError)
        
    # check if nispace object provided
    if nispace_object is not None:
        lgr.info("NiSpace object provided. Validating.")
        nsp = nispace_object
        if isinstance(nispace_object, NiSpace):
            if nsp._check_fit():
                lgr.info("Fitted NiSpace object provided.")
                status["init"] = True
                status["fit"] = True
            else:
                lgr.info("NiSpace object provided but .fit() was not run. Running.")
                status["init"] = True
        else:
            lgr.critical_raise(f"Argument 'nispace_object' must be of type NiSpace not {type(nsp)}!")
            
    # space: data_space and parcellation_space default to the shared space arg
    data_space = space if not data_space else data_space
    parcellation_space = space if not parcellation_space else parcellation_space

    ## INIT
    if not status["init"]:

        # resolve integrated parcellation name (needed for fetch_reference below)
        parc_integrated = None
        if isinstance(parcellation, str):
            parc_integrated = _check_parcellation(parcellation, force_str=True, raise_not_found=False)

        # y
        if y is None:
            lgr.critical_raise("You must provide 'y' data: (list) of volumetric/surface or "
                               "pre-parcellated data, or a fitted 'nispace_object'!", ValueError)

        # x
        if isinstance(x, str):
            x = x.lower()
            if x in reference_lib:
                lgr.info(f"Loading integrated {x} dataset as X data.")
                if x_collection is None or not isinstance(x_collection, str):
                    # set enrichment needs a set collection (sets may overlap); plain analyses a
                    # flat one, where every map appears once
                    x_collection = reference_lib[x].get("default_collection")
                    if xsea:
                        x_collection = reference_lib[x].get("default_set_collection", x_collection)
                    if x_collection is not None:
                        lgr.info(f"Using default {'set ' if xsea else ''}collection "
                                 f"'{x_collection}'.")
                if xsea and x_collection is not None and "set_by" not in fetch_x_kwargs:
                    _coll = fetch_collection(x_collection, x, verbose=False)
                    if "set" not in _coll.columns:
                        _set_colls = [c for c in reference_lib[x].get("collection", {})
                                      if c.endswith("-Sets")]
                        lgr.critical_raise(
                            f"XSEA needs a collection with sets; collection '{x_collection}' of "
                            f"'{x}' has none. Choose a set collection"
                            + (f" (e.g. {_set_colls})" if _set_colls else "")
                            + " or group the maps with fetch_x_kwargs={'set_by': <entity>}.",
                            ValueError)
                fetch_x_kwargs = dict(
                    dataset=x,
                    collection=x_collection,
                    standardize_parcellated=False,
                    parcellation=parc_integrated,
                    # hemisphere selection of raw images happens when they are parcellated
                    hemi=parcellation_hemi if parc_integrated is not None else None,
                    verbose=verbose,
                    **({"set_size_range": (2, None)} if xsea and x_collection is not None else {})
                ) | fetch_x_kwargs
                x = fetch_reference(**fetch_x_kwargs)
                if isinstance(x, tuple):
                    x, null_maps = x
                else:
                    null_maps = None
            else:
                lgr.critical_raise(f"'x' must be a reference dataset ({list(reference_lib.keys())}), "
                                   f"a table or images; got '{x}'.", ValueError)
        else:
            null_maps = None

        # init — pass parcellation as-is; api.fit() resolves integrated names and spaces
        init_kwargs = dict(
            x=x,
            y=y,
            z=z,
            standardize=standardize,
            parcellation=parcellation,
            parcellation_labels=parcellation_labels,
            parcellation_hemi=parcellation_hemi,
            parcellation_space=parcellation_space,
            data_space=data_space,
            n_proc=n_proc,
            seed=seed,
            verbose=verbose,
        ) | init_kwargs
        nsp = NiSpace(**init_kwargs)
    
    ## FIT
    if not status["fit"]:
        nsp.fit(**fit_kwargs)
        status["fit"] = True
        
    ## RETURN status, NiSpace object, pre-loaded nulls
    return status, nsp, null_maps
       
       
@_restore_log_level
def colocalization(y,
                   x=None,
                   z=None,
                   x_collection=None,
                   standardize="xz",
                   space=None,
                   data_space=None,
                   parcellation_space=None,
                   parcellation=_PARC_DEFAULT,
                   parcellation_labels=None,
                   parcellation_hemi=["L", "R"],
                   y_covariates=None,
                   colocalization_method=None,
                   mc_method="fdr_bh",
                   normalize_colocalizations=True,
                   pooled_p=False,
                   plot=True,
                   binary_y=False,
                   n_perm="auto",
                   seed=None,
                   n_proc=1,
                   memmap_path=None,
                   verbose=True,
                   nispace_object=None,
                   fetch_x_kwargs=None,
                   init_kwargs=None,
                   fit_kwargs=None,
                   clean_y_kwargs=None,
                   colocalize_kwargs=None,
                   permute_kwargs=None,
                   correct_p_kwargs=None,
                   plot_kwargs=None):
    """Colocalization workflow.

    Parameters
    ----------
    y : array-like or pandas DataFrame or list
        Input Y data to colocalize with X. Can be a numpy array, pandas DataFrame,
        (list of) path(s) to a file(s) or list of image objects.
    x : str or array-like, default=None
        Input X data. Can be a string indicating a reference dataset ("PET", "mRNA", ...),
        or input types as listed for y. ``None``: ``"PET"`` (unless ``nispace_object`` is
        given).
    z : array-like or None, default=None
        Optional confound data to regress out. Can be "gm", or input types as listed for y.
    x_collection : str or None, default=None
        If x is a string reference dataset, specifies which collection to use. Defaults to
        the dataset's ``default_collection``, or its ``default_set_collection`` when set
        enrichment (XSEA) is run.
    standardize : str, default="xz"
        Which data to standardize. Can contain "x", "y", and/or "z".
    space : str or None, default=None
        Default template space for both the data images and the parcellation. Used
        to resolve ``data_space``/``parcellation_space`` when those are not given. None:
        unspecified MNI space (see :class:`~nispace.api.NiSpace`, `data_space`); MNI-to-MNI
        transforms are then never applied.
    data_space : str or None, default=None
        Template space of the input data images. Falls back to ``space`` if falsy.
    parcellation_space : str or None, default=None
        Template space of the parcellation. Falls back to ``space`` if falsy.
    parcellation : str or int, default=_PARC_DEFAULT
        Brain parcellation to use. Can be a string name or integer ID.
    parcellation_labels : array-like or None, default=None
        Optional labels for the parcellation regions.
    parcellation_hemi : list of str, default=["L", "R"]
        Hemispheres to include. Forwarded to ``NiSpace`` initialization and, if
        ``x`` is a reference dataset string, to :func:`~nispace.datasets.fetch_reference`.
    y_covariates : array-like or None, default=None
        Optional covariates to regress from Y data. If given, :meth:`NiSpace.clean_y`
        is run with ``how="between"`` before colocalization.
    colocalization_method : str or list, default=None
        Method(s) to use for colocalization. When ``None``, defaults to
        ``"pearson"`` if ``binary_y=True``, otherwise ``"spearman"``. See
        :meth:`NiSpace.colocalize` for the full list of supported methods.
    mc_method : str or list, default="fdr_bh"
        Multiple-comparisons correction method(s), forwarded to :meth:`NiSpace.correct_p`.
        If a list, each method is applied and stored separately.
    normalize_colocalizations : bool, default=True
        Whether to call :meth:`NiSpace.normalize_colocalizations` after correction
        (z-scores observed colocalizations against their null distribution). Failures
        are caught and logged as a warning rather than raised.
    pooled_p : str or bool, default=False
        How to aggregate across Y maps before computing p-values. ``False`` (default)
        computes one p-value per Y×X pair. ``"mean"`` or ``"median"`` averages
        colocalizations across Y maps first and returns one p-value per X map.
        ``"auto"`` uses ``False`` for a single Y map and ``"mean"`` otherwise.
    plot : bool, default=True
        Whether to generate visualization plots.
    binary_y : bool, default=False
        Set if Y is binary (e.g. binary lesion/cluster masks). Forces
        ``NiSpace(binary_y=True)``, which prevents Y from being z-scored regardless
        of ``standardize`` and drives the ``colocalization_method=None`` dynamic
        default toward ``"pearson"``. Not relevant to permutation here, since this
        function always permutes ``what="maps"`` (the ``binary_y`` restriction on
        ``permute(what="groups")`` only applies to :func:`group_colocalization`).
    n_perm : int or "auto", default="auto"
        Number of permutations for null distribution. ``"auto"``: inherited from
        provided null maps (e.g., ``nimare_nulls`` or ``permute_kwargs["maps_nulls"]``),
        otherwise 10000. ``0`` (or ``None``) skips
        permutation testing entirely: only the raw colocalizations are computed
        (``nsp.get_colocalizations()``), and ``correct_p()``/``normalize_colocalizations()``
        are also skipped. Mirrors :meth:`NiSpace.correlate_within_region`'s own
        ``n_perm=0``/``None`` convention ("rho only, no p-values"). Calling ``nsp.get_p_values()`` afterward
        raises ``ValueError``/``KeyError`` rather than computing anything.
    seed : int or None, default=None
        Random seed for reproducibility.
    n_proc : int, default=1
        Number of processes for parallel computation.
    memmap_path : str, Path, True, or None, default=None
        Keep the permutation null maps on disk (``.npy`` memmap) instead of in RAM:
        a file path, or ``True`` for a new temporary file. Use it when NiSpace warns
        that the null maps take a lot of memory. Passed to
        :meth:`~nispace.NiSpace.permute`.
    verbose : bool, default=True
        Whether to print progress messages.
    nispace_object : NiSpace or None, default=None
        A NiSpace object to use instead of ``x``, ``y``, ``z`` and ``x_collection``
        (giving them as well raises ``TypeError``); fitted if it is not yet.
    fetch_x_kwargs : dict, optional
        Additional arguments for fetching X data.
    init_kwargs : dict, optional
        Additional arguments for NiSpace initialization.
    fit_kwargs : dict, optional
        Additional arguments for ``NiSpace.fit()``.
    clean_y_kwargs : dict, optional
        Additional arguments for Y data cleaning.
    colocalize_kwargs : dict, optional
        Additional arguments for colocalization.
    permute_kwargs : dict, optional
        Additional arguments for permutation testing.
    correct_p_kwargs : dict, optional
        Additional arguments for p-value correction.
    plot_kwargs : dict, optional
        Additional arguments for plotting.
        Each ``*_kwargs`` dict goes to its step. A key that duplicates a parameter
        of this function (e.g. ``n_perm``) or that the workflow sets itself raises
        ``TypeError``, as does a dict for a step that does not run (e.g.
        ``permute_kwargs`` with ``n_perm=0``). All dicts are checked before any data
        are loaded.

    Returns
    -------
    nsp : NiSpace
        The NiSpace object containing all results; access them with
        ``nsp.get_colocalizations()``, ``nsp.get_p_values()`` etc.
    """
    _check_object_inputs("colocalization", nispace_object, x=x, y=y, z=z, x_collection=x_collection)
    if x is None and nispace_object is None:
        x = "PET"
    verbose = set_log(lgr, verbose)
    # kwarg dicts
    fetch_x_kwargs = {} if fetch_x_kwargs is None else dict(fetch_x_kwargs)
    init_kwargs = {} if init_kwargs is None else dict(init_kwargs)
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    clean_y_kwargs = {} if clean_y_kwargs is None else dict(clean_y_kwargs)
    colocalize_kwargs = {} if colocalize_kwargs is None else dict(colocalize_kwargs)
    permute_kwargs = {} if permute_kwargs is None else dict(permute_kwargs)
    correct_p_kwargs = {} if correct_p_kwargs is None else dict(correct_p_kwargs)
    plot_kwargs = {} if plot_kwargs is None else dict(plot_kwargs)
    if colocalization_method is None:
        colocalization_method = "pearson" if binary_y else "spearman"
    if isinstance(colocalization_method, str):
        colocalization_method = [colocalization_method]
    _check_colocalization_steps(
        "colocalization", x, nispace_object, y_covariates, n_perm, plot, colocalization_method,
        dict(fetch_x_kwargs=fetch_x_kwargs, init_kwargs=init_kwargs, fit_kwargs=fit_kwargs,
             clean_y_kwargs=clean_y_kwargs, colocalize_kwargs=colocalize_kwargs,
             permute_kwargs=permute_kwargs, correct_p_kwargs=correct_p_kwargs,
             plot_kwargs=plot_kwargs))
    if binary_y:
        init_kwargs.setdefault("binary_y", True)

    ## COMMON FUNCTIONS: COLOC METHOD VALIDATION, DATA LOADING, INIT,
    status, nsp, null_maps = _workflow_base(
        x=x, y=y, z=z,
        x_collection=x_collection,
        space=space,
        data_space=data_space,
        parcellation_space=parcellation_space,
        #x_load_nulls=x_load_nulls,
        standardize=standardize,
        parcellation=parcellation,
        parcellation_labels=parcellation_labels,
        parcellation_hemi=parcellation_hemi,
        colocalization_method=colocalization_method,
        n_proc=n_proc,
        verbose=verbose,
        nispace_object=nispace_object,
        fetch_x_kwargs=fetch_x_kwargs,
        init_kwargs=init_kwargs,
        fit_kwargs=fit_kwargs,
        seed=seed,
        xsea=colocalize_kwargs.get("xsea", False) or permute_kwargs.get("xsea", False),
    )
    status = status | {fun: False for fun in ["clean_y", "colocalize", "permute", "correct_p"]}   
    
    ## CLEAN Y
    if not status["clean_y"] and y_covariates is not None:
        clean_y_kwargs = dict(
            how="between",
            covariates_between=y_covariates,
            n_proc=n_proc,
            verbose=verbose,
        ) | clean_y_kwargs
        nsp.clean_y(**clean_y_kwargs)
        status["clean_y"] = True
    
    ## COLOCALIZE
    # xsea must be same for colocalization and permutation
    if colocalize_kwargs.get("xsea", False) or permute_kwargs.get("xsea", False):
        colocalize_kwargs["xsea"] = True
        permute_kwargs["xsea"] = True
    if not status["colocalize"]:
        for method in colocalization_method:
            colocalize_kwargs_curr = dict(
                method=method,
                regress_z=True,
                n_proc=n_proc,
                seed=seed,
                verbose=verbose,
            ) | colocalize_kwargs
            nsp.colocalize(**colocalize_kwargs_curr)
        status["colocalize"] = True
        
    ## PERMUTE
    if n_perm and not status["permute"]:
        for method in colocalization_method:
            permute_kwargs_curr = dict(
                what="maps",
                maps_which="X",
                maps_nulls=null_maps,
                method=method,
                pooled_p=pooled_p,
                n_perm=n_perm,
                seed=seed,
                n_proc=n_proc,
                verbose=verbose,
                memmap_path=memmap_path,
            ) | permute_kwargs
            nsp.permute(**permute_kwargs_curr)
        permuted = nsp._get_last(perm=None)
        status["permute"] = True
    else:
        permuted = None
        if not n_perm:
            lgr.info("n_perm=0 (or None): skipping permutation testing. "
                     "Only raw colocalizations are computed.")

    ## CORRECT
    mc_methods = ([mc_method] if isinstance(mc_method, str) else list(mc_method))
    if n_perm and not status["correct_p"]:
        for mc_m in mc_methods:
            nsp.correct_p(**{"mc_method": mc_m, "verbose": verbose} | correct_p_kwargs)
        status["correct_p"] = True

    ## ZSCORE (not for PaSTA, which has no null distribution)
    if normalize_colocalizations and n_perm and nsp._last_settings.get("maps_method") != "pasta":
        nsp.normalize_colocalizations()

    ## VIZ
    if plot:
        for method in colocalization_method:
            plot_kwargs_curr = dict(
                method=method,
                permute_what=permuted,
                verbose=verbose,
            ) | plot_kwargs
            nsp.plot(**plot_kwargs_curr)

    return nsp


@_restore_log_level
def group_colocalization(y, design,
                         x=None,
                         z=None,
                         x_collection=None,
                         standardize="xz",
                         space=None,
                         data_space=None,
                         parcellation_space=None,
                         parcellation=_PARC_DEFAULT,
                         parcellation_labels=None,
                         parcellation_hemi=["L", "R"],
                         colocalization_method="spearman",
                         comparison_method=None,
                         mc_method="fdr_bh",
                         normalize_colocalizations=True,
                         dependent=None,
                         plot_design_between=True,
                         plot=True,
                         n_perm=10000,
                         seed=None,
                         n_proc=1,
                         memmap_path=None,
                         verbose=True,
                         nispace_object=None,
                         fetch_x_kwargs=None,
                         init_kwargs=None,
                         fit_kwargs=None,
                         clean_y_kwargs=None,
                         transform_y_kwargs=None,
                         colocalize_kwargs=None,
                         permute_kwargs=None,
                         correct_p_kwargs=None,
                         plot_kwargs=None,
                         paired=None):
    """Group-comparison colocalization workflow.

    Compares Y maps between two groups of individual subjects/observations
    (e.g. patients vs. controls), reduces the comparison to a single effect-size
    map via :meth:`NiSpace.transform_y`, and colocalizes that map with X while
    testing significance via group-label permutation.

    Parameters
    ----------
    y : array-like or pandas DataFrame or list
        Input Y data: one map per individual subject/observation (not group-level
        summary maps). Passed straight through to ``NiSpace.fit``.
    design : list, array-like, or pandas DataFrame
        Group (and, if ``dependent=True``, subject) labels, one row per row of ``y``
        (row count must match the number of Y maps, else raises ``ValueError``). Accepted forms:

        - 1-D list/array/Series: group labels (any two values, e.g. 0/1 or
          ``"HC"``/``"AN"``). Raises ``ValueError`` if ``dependent=True`` (a 1-D input
          cannot carry subject IDs).
        - 2-D ``ndarray``: columns ``["groups"(, "subjects"), V0, V1, ...]``
          (subjects column only if ``dependent=True``).
        - ``DataFrame``: must have a ``"groups"`` column (and a ``"subjects"``
          column if ``dependent=True``).

        Any columns beyond the mandatory group(+subject) column(s) are treated as
        Y covariates and automatically regressed out via :meth:`NiSpace.clean_y`
        (see ``clean_y_kwargs`` below).
    x : str or array-like, default=None
        Input X data. Can be a string indicating a reference dataset ("PET", "mRNA", ...),
        or input types as listed for y. ``None``: ``"PET"`` (unless ``nispace_object`` is
        given).
    z : array-like or None, default=None
        Optional confound data to regress out. Can be "gm", or input types as listed for y.
    x_collection : str or None, default=None
        If x is a string reference dataset, specifies which collection to use. Defaults to
        the dataset's ``default_collection``, or its ``default_set_collection`` when set
        enrichment (XSEA) is run.
    standardize : str, default="xz"
        Which data to standardize. Can contain "x", "y", and/or "z".
    space : str or None, default=None
        Default template space for both the data images and the parcellation. Used
        to resolve ``data_space``/``parcellation_space`` when those are not given. None:
        unspecified MNI space (see :class:`~nispace.api.NiSpace`, `data_space`); MNI-to-MNI
        transforms are then never applied.
    data_space : str or None, default=None
        Template space of the input data images. Falls back to ``space`` if falsy.
    parcellation_space : str or None, default=None
        Template space of the parcellation. Falls back to ``space`` if falsy.
    parcellation : str or int, default=_PARC_DEFAULT
        Brain parcellation to use. Can be a string name or integer ID.
    parcellation_labels : array-like or None, default=None
        Optional labels for the parcellation regions.
    parcellation_hemi : list of str, default=["L", "R"]
        Hemispheres to include. Forwarded to ``NiSpace`` initialization and, if
        ``x`` is a reference dataset string, to :func:`~nispace.datasets.fetch_reference`.
    colocalization_method : str or list, default="spearman"
        Method(s) to use for colocalization. Unlike :func:`colocalization`, this is a
        static default (no ``binary_y``-driven dynamic default) — this function does
        not support binary Y, since :meth:`NiSpace.transform_y` (always run here) and
        group-label permutation are both incompatible with ``binary_y=True``. See
        :meth:`NiSpace.colocalize` for the full list of supported methods.
    comparison_method : str or None, default=None
        Formula passed to :meth:`NiSpace.transform_y` to reduce Y to a single
        group-comparison effect-size map. When ``None``, defaults to ``"hedges(a,b)"``
        if ``dependent=False``, otherwise ``"pairedcohen(a,b)"``. This transform is then
        reused as ``Y_transform`` for colocalization, permutation, plotting, and
        result retrieval.

        **Direction:** ``a`` is the smaller or alphabetically first group label in
        ``design``, so with 0 = control and 1 = patient, ``"hedges(a,b)"`` is
        control minus patient. Write the group labels in place of ``a``/``b`` to set
        the direction explicitly, e.g. ``"hedges(patient,control)"``,
        ``"hedges(patient-control)"`` or ``"hedges(1,0)"``. The log lists which label
        is ``a`` and which is ``b``; with ``a``/``b`` placeholders, it also warns. See
        :meth:`NiSpace.transform_y`.
    mc_method : str or list, default="fdr_bh"
        Multiple-comparisons correction method(s), forwarded to :meth:`NiSpace.correct_p`.
        If a list, each method is applied and stored separately.
    normalize_colocalizations : bool, default=True
        Whether to call :meth:`NiSpace.normalize_colocalizations` after correction.
    dependent : bool, default=False (``None``)
        Whether the groups are dependent, i.e. matched by subject (e.g. pre/post, or matched
        case-control pairs). Governs ``design`` parsing rules, the dynamic default of
        ``comparison_method``, and is passed to :meth:`NiSpace.permute` as
        ``groups_dependent``.
    plot_design_between : bool, default=True
        Whether to plot the between-subject design matrix (diagnostic only). Only
        takes effect when ``design`` has covariate columns that trigger
        :meth:`NiSpace.clean_y`.
    plot : bool, default=True
        Whether to generate visualization plots.
    n_perm : int, default=10000
        Number of permutations for null distribution. ``0`` (or ``None``) skips
        permutation testing entirely: only the raw group-comparison colocalizations
        are computed, and ``correct_p()``/``normalize_colocalizations()`` are also
        skipped. Mirrors :meth:`NiSpace.correlate_within_region`'s own ``n_perm=0``/
        ``None`` convention.
    seed : int or None, default=None
        Random seed for reproducibility.
    n_proc : int, default=1
        Number of processes for parallel computation.
    memmap_path : str, Path, True, or None, default=None
        Keep the permutation null maps on disk (``.npy`` memmap) instead of in RAM:
        a file path, or ``True`` for a new temporary file. Use it when NiSpace warns
        that the null maps take a lot of memory. Passed to
        :meth:`~nispace.NiSpace.permute`.
    verbose : bool, default=True
        Whether to print progress messages.
    nispace_object : NiSpace or None, default=None
        A NiSpace object to use instead of ``x``, ``y``, ``z`` and ``x_collection``
        (giving them as well raises ``TypeError``); fitted if it is not yet.
    fetch_x_kwargs : dict, optional
        Additional arguments for fetching X data.
    init_kwargs : dict, optional
        Additional arguments for NiSpace initialization.
    fit_kwargs : dict, optional
        Additional arguments for ``NiSpace.fit()``.
    clean_y_kwargs : dict, optional
        Additional arguments for Y data cleaning. Auto-triggered based on ``design``
        having covariate columns beyond ``"groups"``(+``"subjects"``) — unlike
        :func:`colocalization`, there is no separate ``y_covariates`` flag here.
    transform_y_kwargs : dict, optional
        Additional arguments for :meth:`NiSpace.transform_y`. Always runs (no
        conditional gate other than a pre-fitted ``nispace_object``).
    colocalize_kwargs : dict, optional
        Additional arguments for colocalization.
    permute_kwargs : dict, optional
        Additional arguments for permutation testing. Note ``what="groups"`` is
        forced last in the internal merge and cannot be overridden here.
    correct_p_kwargs : dict, optional
        Additional arguments for p-value correction.
    plot_kwargs : dict, optional
        Additional arguments for plotting.
        Each ``*_kwargs`` dict goes to its step. A key that duplicates a parameter
        of this function (e.g. ``n_perm``) or that the workflow sets itself raises
        ``TypeError``, as does a dict for a step that does not run (e.g.
        ``permute_kwargs`` with ``n_perm=0``). All dicts are checked before any data
        are loaded.
    paired : bool, optional
        Deprecated alias of ``dependent`` (renamed in 0.1.0); will be removed in 0.2.0.

    Returns
    -------
    nsp : NiSpace
        The NiSpace object containing all results; access them with
        ``nsp.get_colocalizations()``, ``nsp.get_p_values()`` etc.
    """
    _check_object_inputs("group_colocalization", nispace_object, x=x, y=y, z=z, x_collection=x_collection)
    if x is None and nispace_object is None:
        x = "PET"
    verbose = set_log(lgr, verbose)
    dependent = bool(_resolve_renamed(lgr, "paired", paired, "dependent", dependent,
                                      removed_in="0.2.0"))  # deprecated alias (#89)
    # kwarg dicts
    fetch_x_kwargs = {} if fetch_x_kwargs is None else dict(fetch_x_kwargs)
    init_kwargs = {} if init_kwargs is None else dict(init_kwargs)
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    clean_y_kwargs = {} if clean_y_kwargs is None else dict(clean_y_kwargs)
    transform_y_kwargs = {} if transform_y_kwargs is None else dict(transform_y_kwargs)
    colocalize_kwargs = {} if colocalize_kwargs is None else dict(colocalize_kwargs)
    permute_kwargs = {} if permute_kwargs is None else dict(permute_kwargs)
    correct_p_kwargs = {} if correct_p_kwargs is None else dict(correct_p_kwargs)
    plot_kwargs = {} if plot_kwargs is None else dict(plot_kwargs)

    ## COMMON FUNCTIONS: DATA LOADING, INIT, YCOLOC METHOD VALIDATION
    if isinstance(colocalization_method, str):
        colocalization_method = [colocalization_method]
    _check_group_steps(
        "group_colocalization", x, nispace_object, design, dependent, n_perm, plot,
        colocalization_method,
        dict(fetch_x_kwargs=fetch_x_kwargs, init_kwargs=init_kwargs, fit_kwargs=fit_kwargs,
             clean_y_kwargs=clean_y_kwargs, transform_y_kwargs=transform_y_kwargs,
             colocalize_kwargs=colocalize_kwargs, permute_kwargs=permute_kwargs,
             correct_p_kwargs=correct_p_kwargs, plot_kwargs=plot_kwargs))
    status, nsp, _ = _workflow_base(
        x=x, y=y, z=z,
        x_collection=x_collection,
        #x_load_nulls=False,
        space=space,
        data_space=data_space,
        parcellation_space=parcellation_space,
        standardize=standardize,
        parcellation=parcellation,
        parcellation_labels=parcellation_labels,
        parcellation_hemi=parcellation_hemi,
        colocalization_method=colocalization_method,
        n_proc=n_proc,
        verbose=verbose,
        nispace_object=nispace_object,
        fetch_x_kwargs=fetch_x_kwargs,
        init_kwargs=init_kwargs,
        fit_kwargs=fit_kwargs,
        seed=seed,
        xsea=colocalize_kwargs.get("xsea", False) or permute_kwargs.get("xsea", False),
    )
    status = status | {fun: False for fun in ["clean_y", "transform_y", "colocalize", "permute", "correct_p"]}   
      
    ## DESIGN MATRIX HANDLING
    # ensure dtype and format
    # 1d
    if isinstance(design, (list, tuple)) or \
        (isinstance(design, (np.ndarray, pd.Series)) and design.ndim==1):
        if dependent:
            lgr.critical_raise("If dependent==True, design must have two columns: 'group' and 'subjects'.",
                               ValueError)
        else:
            lgr.info("1d array provided for design. Assuming this to be group labels.")
            design = pd.DataFrame(
                {"groups": np.array(design)}, 
                index=nsp._y_lab
            )
    # 2darray
    elif isinstance(design, np.ndarray) and design.ndim==2:
        if dependent:
            lgr.info("2d array provided for design with dependent==True. Assuming first column "
                     "to be group labels, second column to be subjects, and remaining to be covariates.")
            design = pd.DataFrame(
                design, 
                columns=["groups", "subjects"] + [f"V{i}" for i in range(design.shape[1] - 2)],
                index=nsp._y_lab
            )
        else:
            lgr.info("2d array provided for design. Assuming first column to be group labels, "
                     "second column to be subjects.")
            design = pd.DataFrame(
                design, 
                columns=["groups"] + [f"V{i}" for i in range(design.shape[1] - 1)],
                index=nsp._y_lab
            )
    # dataframe
    elif isinstance(design, pd.DataFrame):
        lgr.info("DataFrame provided for design. Expecting 'groups' and, if dependent==True, 'subjects' columns.")
        if dependent:
            if "groups" not in design.columns or "subjects" not in design.columns:
                lgr.critical_raise("If a DataFrame is passed for design with dependent==True, "
                                   "it must have a 'groups' and a 'subjects' column.",
                                   KeyError)
        else:
            if "groups" not in design.columns:
                lgr.critical_raise("If a DataFrame is passed for design, it must have a 'groups' column.",
                                   KeyError)
    # unrecognized type
    else:
        lgr.critical_raise("'design' must be a list, ndarray, Series, or DataFrame!",
                           TypeError)
    # check dimensions
    lgr.info(f"Design matrix of shape {design.shape}. Assuming {design.shape[0]} subjects/maps.")
    n_y = len(y) if y is not None else nsp._Y.shape[0]
    if design.shape[0] != n_y:
        lgr.critical_raise(f"The number of rows in design matrix {design.shape[0]} must equal "
                           f"the number of Y maps {n_y}!",
                           ValueError)
    
    ## CLEAN Y
    if not status["clean_y"] and \
        ((not dependent and design.shape[1] > 1) or (dependent and design.shape[1] > 2)):
        if not dependent:
            y_covariates = design.iloc[:, 1:]       # exclude groups
            protect = design[["groups"]]
        else:
            y_covariates = design.iloc[:, 2:]       # exclude groups and subjects
            # clean_y one-hot encodes "groups"/"subjects" columns (subject effects) whatever their dtype
            protect = design[["groups", "subjects"]]
        clean_y_kwargs = dict(
            how="between",
            covariates_between=y_covariates,
            protect=protect,
            plot_design_between=plot_design_between,
            n_proc=n_proc,
            verbose=verbose,
        ) | clean_y_kwargs
        nsp.clean_y(**clean_y_kwargs)
        status["clean_y"] = True

    ## TRANSFORM
    if not status["transform_y"]:
        if comparison_method is None and not dependent:
            comparison_method = "hedges(a,b)"
        elif comparison_method is None and dependent:
            comparison_method = "pairedcohen(a,b)"
        transform_y_kwargs = dict(
            transform=comparison_method,
            groups=design["groups"],
            subjects=design["subjects"] if dependent else None,
            verbose=verbose,
        ) | transform_y_kwargs
        nsp.transform_y(**transform_y_kwargs)
        status["transform_y"] = True
    
    ## COLOCALIZE
    if not status["colocalize"]:
        for method in colocalization_method:
            colocalize_kwargs_curr = dict(
                method=method,
                Y_transform=comparison_method,
                regress_z=True,
                n_proc=n_proc,
                seed=seed,
                verbose=verbose,
            ) | colocalize_kwargs
            nsp.colocalize(**colocalize_kwargs_curr)
        status["colocalize"] = True
        
    ## PERMUTE
    if n_perm and not status["permute"]:
        for method in colocalization_method:
            permute_kwargs_curr = dict(
                method=method,
                Y_transform=comparison_method,
                groups_dependent=dependent,
                groups_strategy="shuffle",
                n_perm=n_perm,
                seed=seed,
                n_proc=n_proc,
                verbose=verbose,
                memmap_path=memmap_path,
            ) | permute_kwargs | {"what": "groups"}
            nsp.permute(**permute_kwargs_curr)
        permute_what = "groups"
        status["permute"] = True
    else:
        permute_what = None
        if not n_perm:
            lgr.info("n_perm=0 (or None): skipping permutation testing. "
                     "Only raw colocalizations are computed.")

    ## CORRECT
    mc_methods = ([mc_method] if isinstance(mc_method, str) else list(mc_method))
    if n_perm and not status["correct_p"]:
        for mc_m in mc_methods:
            nsp.correct_p(**{"mc_method": mc_m, "verbose": verbose} | correct_p_kwargs)
        status["correct_p"] = True

    ## ZSCORE (not for PaSTA, which has no null distribution)
    if normalize_colocalizations and n_perm and nsp._last_settings.get("maps_method") != "pasta":
        nsp.normalize_colocalizations()

    ## VIZ
    if plot:
        for method in colocalization_method:
            plot_kwargs_curr = dict(
                method=method,
                permute_what=permute_what,
                Y_transform=comparison_method,
                verbose=verbose,
            ) | plot_kwargs
            nsp.plot(**plot_kwargs_curr)

    return nsp


@_restore_log_level
def paired_colocalization(y,
                          x,
                          z=None,
                          standardize="xz",
                          space=None,
                          data_space=None,
                          parcellation_space=None,
                          parcellation=_PARC_DEFAULT,
                          parcellation_labels=None,
                          parcellation_hemi=["L", "R"],
                          colocalization_method="spearman",
                          pooled_p="mean",
                          plot=True,
                          n_perm=10000,
                          seed=None,
                          n_proc=1,
                          verbose=True,
                          nispace_object=None,
                          init_kwargs=None,
                          fit_kwargs=None,
                          colocalize_kwargs=None,
                          permute_kwargs=None,
                          plot_kwargs=None):
    """Within-pair colocalization workflow (SPICE test).

    Tests whether within-pair correspondence between two brain map modalities
    (correlation across parcels per pair, averaged over pairs) is significantly
    greater than between-pair correspondence. The null distribution is built by
    permuting pair labels on the precomputed N×N colocalization matrix.

    "Pairs" can be subjects (structure vs. function per person), studies (one
    map per study in a meta-analytic context), neurochemical targets (tracers
    grouped by target), or any other unit for which matched maps exist in both
    modalities.

    Reference: :cite:`weinstein2021`.

    Parameters
    ----------
    y : array-like, DataFrame, or list
        Modality A — N brain maps, one per pair. Same ordering as ``x``
        is required; matching is done positionally.
    x : array-like, DataFrame, or list
        Modality B — N brain maps in the same pair order as ``y``.
        Unlike other workflow functions, ``x`` is expected to be individual-level
        data, not a reference dataset string — this is a usage contract (there is
        no ``x_collection`` parameter here and no dedicated runtime check forbidding
        a string), not an enforced validation.
    z : array-like, DataFrame, or list, optional
        Covariate maps, regressed from X and Y before correlating (partial correlation;
        :meth:`NiSpace.colocalize` with ``regress_z=True``, the default).
    standardize : str, default="xz"
        Which data to z-standardize (parcels). Can contain "x", "y", "z".
    space : str or None
        Image space for parcellation and data loading (None: unspecified MNI space).
    data_space : str or None
        Override for the data image space.
    parcellation_space : str or None
        Override for the parcellation space.
    parcellation : str or int, default=_PARC_DEFAULT
        Brain parcellation to use.
    parcellation_labels : array-like or None
        Optional subset of parcellation region labels.
    parcellation_hemi : list, default=["L", "R"]
        Hemispheres to include.
    colocalization_method : str, default="spearman"
        Colocalization method. Produces an N×N correlation matrix.
    pooled_p : str, default="mean"
        Aggregation used for the within-pair statistic: ``"mean"`` or
        ``"median"`` of the N diagonal entries. ``"auto"`` resolves to
        ``"mean"``. ``False`` is not supported and falls back to ``"mean"``.
        For ``colocalization_method`` in {"pearson", "spearman"}, the diagonal entries are always
        aggregated on the Fisher-z scale -- if ``colocalize_kwargs`` overrides
        ``r_to_z=False``, the values are transformed on the fly for this
        aggregation step only (the underlying stored ``"rho"`` stays raw);
        averaging raw correlation coefficients is never a valid choice here.
    plot : bool, default=True
        Whether to generate a plot after permutation, via ``nsp.plot(permute_what="pairs")``
        (relies on :meth:`NiSpace.plot`'s own ``kind="categorical"`` default — not
        passed explicitly here).
    n_perm : int, default=10000
        Number of subject-label permutations for the null distribution. ``0`` (or
        ``None``) skips permutation testing entirely: only the raw N×N colocalization
        matrix is computed (via ``nsp.get_colocalizations()``); ``nsp.get_p_values()``
        is not available afterward. Mirrors :meth:`NiSpace.correlate_within_region`'s
        own ``n_perm=0``/``None`` convention.
    seed : int or None
        Random seed for reproducibility.
    n_proc : int, default=1
        Parallel workers (passed to NiSpace init; not used by the fast
        vectorised pair permutation itself).
    verbose : bool, default=True
        Whether to print progress messages.
    nispace_object : NiSpace or None
        NiSpace object to use instead of ``x``, ``y`` and ``z`` (giving them as well raises
        ``TypeError``); fitted if it is not yet.
    init_kwargs : dict, optional
        Extra keyword arguments for :class:`NiSpace` initialisation.
    fit_kwargs : dict, optional
        Extra keyword arguments for :meth:`NiSpace.fit`.
    colocalize_kwargs : dict, optional
        Extra keyword arguments for :meth:`NiSpace.colocalize`.
    permute_kwargs : dict, optional
        Extra keyword arguments for :meth:`NiSpace.permute`.
    plot_kwargs : dict, optional
        Extra keyword arguments for :meth:`NiSpace.plot`.
        Each ``*_kwargs`` dict goes to its step. A key that duplicates a parameter
        of this function (e.g. ``n_perm``) or that the workflow sets itself raises
        ``TypeError``, as does a dict for a step that does not run (e.g.
        ``permute_kwargs`` with ``n_perm=0``). All dicts are checked before any data
        are loaded.

    Returns
    -------
    nsp : NiSpace
        Fitted NiSpace object. Use :meth:`~NiSpace.get_colocalizations` to
        retrieve the N×N pairwise matrix, :meth:`~NiSpace.get_p_values` for
        the within-pair vs. between-pair p-value (shape 1×1), and
        :meth:`~NiSpace.plot` to re-draw the visualization.
    """
    _check_object_inputs("paired_colocalization", nispace_object, x=x, y=y, z=z)
    verbose = set_log(lgr, verbose)
    init_kwargs = {} if init_kwargs is None else dict(init_kwargs)
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    colocalize_kwargs = {} if colocalize_kwargs is None else dict(colocalize_kwargs)
    permute_kwargs = {} if permute_kwargs is None else dict(permute_kwargs)
    plot_kwargs = {} if plot_kwargs is None else dict(plot_kwargs)

    if isinstance(colocalization_method, str):
        colocalization_method = [colocalization_method]
    _check_step_kwargs(
        "paired_colocalization",
        dict(init_kwargs=init_kwargs, fit_kwargs=fit_kwargs, colocalize_kwargs=colocalize_kwargs,
             permute_kwargs=permute_kwargs, plot_kwargs=plot_kwargs),
        unused=_base_unused(x, nispace_object) | {
            "permute_kwargs": None if n_perm else f"n_perm={n_perm}",
            "plot_kwargs": None if plot else "plot=False"},
        methods=colocalization_method)

    status, nsp, _ = _workflow_base(
        x=x, y=y, z=z,
        x_collection=None,
        space=space,
        data_space=data_space,
        parcellation_space=parcellation_space,
        standardize=standardize,
        parcellation=parcellation,
        parcellation_labels=parcellation_labels,
        parcellation_hemi=parcellation_hemi,
        colocalization_method=colocalization_method,
        n_proc=n_proc,
        verbose=verbose,
        nispace_object=nispace_object,
        fetch_x_kwargs={},
        init_kwargs=init_kwargs,
        fit_kwargs=fit_kwargs,
        seed=seed,
    )
    status = status | {fun: False for fun in ["colocalize", "permute"]}

    ## COLOCALIZE
    if not status["colocalize"]:
        for method in colocalization_method:
            nsp.colocalize(**dict(method=method, n_proc=n_proc, seed=seed, verbose=verbose)
                           | colocalize_kwargs)
        status["colocalize"] = True

    ## PERMUTE (SPICE — operates on the precomputed N×N matrix, no re-colocalization)
    if n_perm and not status["permute"]:
        for method in colocalization_method:
            permute_kwargs_curr = dict(
                what="pairs",
                method=method,
                pooled_p=pooled_p,
                n_perm=n_perm,
                seed=seed,
                n_proc=n_proc,
                verbose=verbose,
            ) | permute_kwargs
            nsp.permute(**permute_kwargs_curr)
        status["permute"] = True
    elif not n_perm:
        lgr.info("n_perm=0 (or None): skipping permutation testing. "
                 "Only the raw colocalization matrix is computed.")

    ## VIZ
    if plot:
        for method in colocalization_method:
            plot_kwargs_curr = dict(
                method=method,
                permute_what="pairs" if n_perm else None,
                verbose=verbose,
            ) | plot_kwargs
            nsp.plot(**plot_kwargs_curr)

    return nsp


@_restore_log_level
def correlate_within_region(x,
                            y,
                            standardize=False,
                            space=None,
                            data_space=None,
                            parcellation_space=None,
                            parcellation=_PARC_DEFAULT,
                            parcellation_labels=None,
                            parcellation_hemi=["L", "R"],
                            method="pearson",
                            n_perm=1000,
                            seed=None,
                            n_proc=1,
                            verbose=True,
                            nispace_object=None,
                            init_kwargs=None,
                            fit_kwargs=None,
                            correlate_kwargs=None):
    """Per-parcel, across-subject correlation workflow.

    For each parcel independently, tests whether maps with a higher X value at
    that parcel also have a higher Y value at that parcel, across the set of
    X/Y maps (e.g. subjects) -- the transpose of :func:`colocalization` (which
    correlates across parcels, within a map).

    One of ``x``/``y`` may be a 1D, subject-length vector (or an equivalent
    single-column DataFrame/(n_subjects, 1) array) instead of full brain-map
    data (e.g. an external covariate like age) -- it is broadcast against
    every parcel of the other (2D) side, exactly like
    :meth:`NiSpace.correlate_within_region`'s own ``X=``/``Y=`` override
    contract. Internally, :meth:`NiSpace.fit` needs real 2D map data (it has
    no notion of "this is a subject-length covariate, not a map"; a bare 1D
    vector passed to ``fit()`` directly would be mis-parsed as a single
    already-parcellated map and fail on a parcel-count mismatch) -- so the 2D
    side is used to fit the object, and the 1D side is passed through as a
    direct override afterward. This is transparent to the caller; both
    ``x``/``y`` can simply be passed as given. At least one of ``x``/``y``
    must be 2D.

    The null distribution is built by permuting map identity (not a spatial/
    spin null); the same permutation is applied consistently across all
    parcels within one iteration.

    Parameters
    ----------
    x : array-like or DataFrame
        Modality A -- N brain maps (N x n_parcels), or a length-N 1D subject
        covariate if ``y`` is 2D (see above). Same ordering as ``y`` is
        required; matching is done positionally. Unlike other workflow
        functions, ``x`` is expected to be individual-level data here, not a
        reference dataset string.
    y : array-like, DataFrame, or list
        Modality B, in the same map order as ``x`` -- or a length-N 1D
        subject covariate if ``x`` is 2D (see above).
    standardize : str or bool, default=False
        Which data to z-standardize (parcels). Can contain "x", "y". Defaults to ``False``:
        this z-scores each *map* across its own parcels, which distorts the across-map axis
        this function actually correlates (see :meth:`NiSpace.correlate_within_region`). 
    space : str or None
        Image space for parcellation and data loading (None: unspecified MNI space).
    data_space : str or None
        Override for the data image space.
    parcellation_space : str or None
        Override for the parcellation space.
    parcellation : str or int, default=_PARC_DEFAULT
        Brain parcellation to use.
    parcellation_labels : array-like or None
        Optional subset of parcellation region labels.
    parcellation_hemi : list, default=["L", "R"]
        Hemispheres to include.
    method : {"pearson", "spearman"}, default "pearson"
    n_perm : int, default 1000
        Number of map-identity permutations for the null distribution.
    seed : int or None
        Random seed for reproducibility.
    n_proc : int, default 1
        Parallel workers (passed to NiSpace init).
    verbose : bool, default True
        Whether to print progress messages.
    nispace_object : NiSpace or None
        NiSpace object to use instead of the map data in ``x``/``y`` (map data given as
        well raise ``TypeError``; a 1D covariate is used as usual); fitted if it is not yet.
    init_kwargs : dict, optional
        Extra keyword arguments for :class:`NiSpace` initialisation.
    fit_kwargs : dict, optional
        Extra keyword arguments for :meth:`NiSpace.fit`.
    correlate_kwargs : dict, optional
        Extra keyword arguments for :meth:`NiSpace.correlate_within_region`,
        e.g. ``{"r_to_z": False}`` for raw (non-Fisher-z) correlations --
        Fisher-z is the default there, to align with the rest of the toolbox
        (:func:`colocalization`'s own default).
        Each ``*_kwargs`` dict goes to its step. A key that duplicates a parameter
        of this function (e.g. ``n_perm``) raises ``TypeError``, as do ``init_kwargs``/
        ``fit_kwargs`` with a ``nispace_object`` that does not use them. All dicts are
        checked before any data are loaded.

    Returns
    -------
    nsp : NiSpace
        Fitted NiSpace object. Use
        :meth:`~NiSpace.get_within_region_correlations` to retrieve the
        per-parcel correlation, p-values, and (optionally corrected) results,
        or :meth:`~NiSpace.get_within_region_correlations_omnibus` for a
        single global test across all parcels instead.
    """
    verbose = set_log(lgr, verbose)
    init_kwargs = {} if init_kwargs is None else dict(init_kwargs)
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    correlate_kwargs = {} if correlate_kwargs is None else dict(correlate_kwargs)
    _check_step_kwargs(
        "correlate_within_region",
        dict(init_kwargs=init_kwargs, fit_kwargs=fit_kwargs, correlate_kwargs=correlate_kwargs),
        reserved={"correlate_kwargs": {"X": "x", "Y": "y"}},
        unused=_base_unused(x, nispace_object))

    # 1D-covariate detection: a Series/1D array/list, or a single-column DataFrame/
    # (n_subjects, 1) array, is a subject-length covariate, never a single brain map
    # (this function always needs an across-subject axis, which a lone map doesn't
    # have) -- so this is unambiguous, not a heuristic guess
    def _is_1d(v):
        if isinstance(v, pd.DataFrame):
            return v.shape[1] == 1
        arr = v.values if isinstance(v, pd.Series) else np.asarray(v)
        return arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1)

    def _squeeze_1d(v):
        """(n_subjects, 1) DataFrame/array -> true 1D, matching correlate_within_region_core."""
        if isinstance(v, pd.DataFrame):
            return v.iloc[:, 0]
        if isinstance(v, pd.Series):
            return v
        arr = np.asarray(v)
        return arr[:, 0] if arr.ndim == 2 else arr

    if nispace_object is not None:
        _maps_given = [k for k, v in (("x", x), ("y", y)) if v is not None and not _is_1d(v)]
        if _maps_given:
            lgr.critical_raise(
                f"correlate_within_region(): map data in {', '.join(_maps_given)} would have no "
                "effect: the maps of the given nispace_object are used. Pass either "
                "nispace_object or the maps (1D covariates are fine).", TypeError)
    x_is_1d, y_is_1d = _is_1d(x), _is_1d(y)
    if x_is_1d and y_is_1d:
        lgr.critical_raise("At least one of 'x'/'y' must be full brain-map data "
                           "(N maps x n_parcels) -- both were given as 1D vectors.",
                           ValueError)

    # fit() needs real 2D map data to build parcellation metadata from; when one side
    # is a 1D covariate, fit on the 2D side for both x and y, then pass the covariate
    # through as a direct correlate_within_region(X=/Y=) override below (bypassing
    # fit()/get_x()/get_y() entirely for that side, same as the object-level method)
    fit_x, fit_y = x, y
    if y_is_1d:
        fit_y = x
    elif x_is_1d:
        fit_x = y

    status, nsp, _ = _workflow_base(
        x=fit_x, y=fit_y, z=None,
        x_collection=None,
        space=space,
        data_space=data_space,
        parcellation_space=parcellation_space,
        standardize=standardize,
        parcellation=parcellation,
        parcellation_labels=parcellation_labels,
        parcellation_hemi=parcellation_hemi,
        colocalization_method=[method],
        n_proc=n_proc,
        verbose=verbose,
        nispace_object=nispace_object,
        fetch_x_kwargs={},
        init_kwargs=init_kwargs,
        fit_kwargs=fit_kwargs,
        seed=seed,
    )
    status = status | {"correlate_within_region": False}

    ## CORRELATE WITHIN REGION
    if not status["correlate_within_region"]:
        overrides = {}
        if x_is_1d:
            overrides["X"] = _squeeze_1d(x)
        if y_is_1d:
            overrides["Y"] = _squeeze_1d(y)
        nsp.correlate_within_region(
            **dict(method=method, n_perm=n_perm, seed=seed, verbose=verbose) | overrides
            | correlate_kwargs
        )
        status["correlate_within_region"] = True

    return nsp


@_restore_log_level
def xsea(y,
         x=None,
         z=None,
         x_collection=None,
         x_background=None,
         standardize="xz",
         space=None,
         data_space=None,
         parcellation_space=None,
         parcellation=_PARC_DEFAULT,
         parcellation_labels=None,
         parcellation_hemi=["L", "R"],
         y_covariates=None,
         colocalization_method=None,
         mc_method="fdr_bh",
         normalize_colocalizations=True,
         xsea_aggregation_method=None,
         permute_sets=False,
         pooled_p=False,
         plot=True,
         binary_y=False,
         n_perm="auto",
         seed=None,
         n_proc=1,
         memmap_path=None,
         verbose=True,
         nispace_object=None,
         fetch_x_kwargs=None,
         init_kwargs=None,
         fit_kwargs=None,
         clean_y_kwargs=None,
         colocalize_kwargs=None,
         permute_kwargs=None,
         correct_p_kwargs=None,
         plot_kwargs=None):
    """Set enrichment analysis (XSEA) workflow for group-level map(s).

    Equivalent to :func:`colocalization` with X treated as sets (e.g. gene sets)
    rather than individual maps: colocalizations are computed per set (aggregated
    via ``xsea_aggregation_method``) and Y is permuted to build the null
    distribution, unless ``permute_sets=True`` (see below). All parameters not
    listed below behave exactly as in :func:`colocalization`.

    .. warning::
       Do not use ``mc_method="maxT"``/``"step_maxT"`` to correct across sets.
       maxT compares the *raw* set-level statistics, but their null distributions
       narrow with set size (and within-set coherence), so the smallest sets
       produce nearly every null maximum and absorb the whole error budget --
       large sets become effectively unrejectable, even with a strong true signal.
       FWER stays controlled, but the correction is unbalanced. Use
       ``mc_method="minP"``/``"step_minP"`` (scale-invariant, needs ``n_perm`` of
       roughly ``2 * n_sets / alpha``) or ``"fdr_bh"`` for large collections.

    Parameters
    ----------
    y : array-like or pandas DataFrame or list
        Input Y data to test for set enrichment. Can be a numpy array, pandas
        DataFrame, (list of) path(s) to a file(s) or list of image objects.
    x : str or array-like, default=None
        Input X data, expected to carry set membership (e.g. a "set"/gene-set
        MultiIndex level). Can be a string reference dataset name or input types
        as listed for y. ``None``: ``"mRNA"`` (unless ``nispace_object`` is given).
    z : array-like or None, default=None
        Optional confound data to regress out. Can be "gm", or input types as listed for y.
    x_collection : str or None, default=None
        If x is a string reference dataset, specifies which collection to use. Defaults to
        the dataset's ``default_collection``, or its ``default_set_collection`` when set
        enrichment (XSEA) is run.
    x_background : array-like or None, default=None
        Pool of "background" X maps used as the null when ``permute_sets=True``
        (X-set-membership permutation). If ``None`` and ``x`` is a reference dataset
        string, the dataset's default collection is fetched as the background; otherwise
        the unique maps of ``x`` are used (with a warning). Only with ``permute_sets=True``
        (``TypeError`` otherwise).
    standardize : str, default="xz"
        Which data to standardize. Can contain "x", "y", and/or "z".
    space : str or None, default=None
        Default template space for both the data images and the parcellation. Used
        to resolve ``data_space``/``parcellation_space`` when those are not given. None:
        unspecified MNI space (see :class:`~nispace.api.NiSpace`, `data_space`); MNI-to-MNI
        transforms are then never applied.
    data_space : str or None, default=None
        Template space of the input data images. Falls back to ``space`` if falsy.
    parcellation_space : str or None, default=None
        Template space of the parcellation. Falls back to ``space`` if falsy.
    parcellation : str or int, default=_PARC_DEFAULT
        Brain parcellation to use. Can be a string name or integer ID.
    parcellation_labels : array-like or None, default=None
        Optional labels for the parcellation regions.
    parcellation_hemi : list of str, default=["L", "R"]
        Hemispheres to include. Forwarded to ``NiSpace`` initialization and, if
        ``x`` is a reference dataset string, to :func:`~nispace.datasets.fetch_reference`.
    y_covariates : array-like or None, default=None
        Optional covariates to regress from Y data. If given, :meth:`NiSpace.clean_y`
        is run with ``how="between"`` before colocalization.
    colocalization_method : str or list, default=None
        Method(s) to use for colocalization. When ``None``, defaults to
        ``"pearson"`` if ``binary_y=True``; otherwise ``"pcr"`` if ``permute_sets=True``
        (better calibrated under set-membership permutation than ``"spearman"``, though still
        not fully calibrated once set sizes approach or exceed the parcel count -- see
        ``permute_sets`` below); otherwise ``"spearman"``.
    mc_method : str or list, default="fdr_bh"
        Multiple-comparisons correction method(s), forwarded to :meth:`NiSpace.correct_p`.
        For permutation-based FWER control across sets, prefer ``"minP"``/``"step_minP"``
        over ``"maxT"``/``"step_maxT"``: set-level null distributions narrow with set size,
        so maxT's raw-statistic comparison hands the error budget to the smallest sets.
        For very large collections (thousands of sets), ``"fdr_bh"`` is usually more
        practical, as minP needs ``n_perm`` to grow with the number of sets.
        ``"kminP"`` (min-P tolerating one false positive, generalized FWER) lies between
        FWER and FDR control and is scale-invariant like minP.
    normalize_colocalizations : bool, default=True
        Whether to call :meth:`NiSpace.normalize_colocalizations` after correction.
    xsea_aggregation_method : str or None, default=None
        How to aggregate individual X maps within each set before colocalization.
        One of ``"mean"``, ``"median"``, ``"absmean"``, ``"absmedian"``,
        ``"weightedmean"``, ``"weightedabsmean"`` (weighted variants require a
        ``"weight"`` MultiIndex level on X). When ``None`` (the default here),
        :meth:`NiSpace.colocalize` auto-selects ``"weightedmean"`` if the fetched
        X data has a ``"weight"`` MultiIndex level, otherwise ``"mean"`` -- pass
        an explicit value to opt out of this auto-selection. See
        :meth:`NiSpace.colocalize`.
    permute_sets : bool, default=False
        If ``True``, switches the permutation null from ``what="maps"`` (permuting
        Y, the default) to ``what="sets"`` (X-set-membership permutation using
        ``x_background`` as the pool of maps to reassign to sets). Also switches the
        ``colocalization_method`` dynamic default to ``"pcr"`` (see above). Set permutation is
        known to inflate false positives for correlation-aggregation methods when set members
        are correlated, worse for larger sets -- not recommended as a first choice; kept off by
        default.
    pooled_p : str or bool, default=False
        How to aggregate across Y maps before computing p-values. Same semantics
        as in :func:`colocalization` (fully relevant here).
    plot : bool, default=True
        Whether to generate visualization plots.
    binary_y : bool, default=False
        Set if Y is binary. Forces ``NiSpace(binary_y=True)`` and drives the
        ``colocalization_method=None`` dynamic default toward ``"pearson"``. See
        :func:`colocalization` for the full behavior.
    n_perm : int or "auto", default="auto"
        Number of permutations for null distribution. ``"auto"``: inherited from
        provided null maps, otherwise 10000. See :func:`colocalization`.
    seed : int or None, default=None
        Random seed for reproducibility.
    n_proc : int, default=1
        Number of processes for parallel computation.
    memmap_path : str, Path, True, or None, default=None
        Keep the permutation null maps on disk (``.npy`` memmap) instead of in RAM:
        a file path, or ``True`` for a new temporary file. Use it when NiSpace warns
        that the null maps take a lot of memory. Passed to
        :meth:`~nispace.NiSpace.permute`.
    verbose : bool, default=True
        Whether to print progress messages.
    nispace_object : NiSpace or None, default=None
        A NiSpace object to use instead of ``x``, ``y``, ``z`` and ``x_collection``
        (giving them as well raises ``TypeError``); fitted if it is not yet.
    fetch_x_kwargs : dict, optional
        Additional arguments for fetching X data. Since 'x' resolves to a set-grouped
        collection here, defaults to ``set_size_range=(2, None)`` (pass a different value
        here to override).
    init_kwargs : dict, optional
        Additional arguments for NiSpace initialization.
    fit_kwargs : dict, optional
        Additional arguments for ``NiSpace.fit()``.
    clean_y_kwargs : dict, optional
        Additional arguments for Y data cleaning.
    colocalize_kwargs : dict, optional
        Additional arguments for colocalization. Pre-seeded with
        ``xsea=True``/``xsea_aggregation_method``; explicit caller keys override.
    permute_kwargs : dict, optional
        Additional arguments for permutation testing. Pre-seeded with ``what``,
        ``maps_which="Y"``, ``sets_X_background``; explicit caller keys override.
    correct_p_kwargs : dict, optional
        Additional arguments for p-value correction.
    plot_kwargs : dict, optional
        Additional arguments for plotting.
        Each ``*_kwargs`` dict goes to its step. A key that duplicates a parameter
        of this function (e.g. ``n_perm``) or that the workflow sets itself raises
        ``TypeError``, as does a dict for a step that does not run (e.g.
        ``permute_kwargs`` with ``n_perm=0``). All dicts are checked before any data
        are loaded.

    Returns
    -------
    nsp : NiSpace
        The NiSpace object containing all results; access them with
        ``nsp.get_colocalizations()``, ``nsp.get_p_values()`` etc.
    """
    _check_object_inputs("xsea", nispace_object, x=x, y=y, z=z, x_collection=x_collection)
    if x is None and nispace_object is None:
        x = "mRNA"
    verbose = set_log(lgr, verbose)
    # kwarg dicts
    fetch_x_kwargs = {} if fetch_x_kwargs is None else dict(fetch_x_kwargs)
    init_kwargs = {} if init_kwargs is None else dict(init_kwargs)
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    clean_y_kwargs = {} if clean_y_kwargs is None else dict(clean_y_kwargs)
    colocalize_kwargs = {} if colocalize_kwargs is None else dict(colocalize_kwargs)
    permute_kwargs = {} if permute_kwargs is None else dict(permute_kwargs)
    correct_p_kwargs = {} if correct_p_kwargs is None else dict(correct_p_kwargs)
    plot_kwargs = {} if plot_kwargs is None else dict(plot_kwargs)
    if colocalization_method is None:
        colocalization_method = "pearson" if binary_y else ("pcr" if permute_sets else "spearman")
    _check_colocalization_steps(
        "xsea", x, nispace_object, y_covariates, n_perm, plot, colocalization_method,
        dict(fetch_x_kwargs=fetch_x_kwargs, init_kwargs=init_kwargs, fit_kwargs=fit_kwargs,
             clean_y_kwargs=clean_y_kwargs, colocalize_kwargs=colocalize_kwargs,
             permute_kwargs=permute_kwargs, correct_p_kwargs=correct_p_kwargs,
             plot_kwargs=plot_kwargs),
        reserved=_merge_reserved(_XSEA_RESERVED, {"permute_kwargs": {
            "what": "permute_sets", "sets_X_background": "x_background"}}))
    if binary_y:
        init_kwargs.setdefault("binary_y", True)

    # GET THE BACKGROUND
    if x_background is not None and not permute_sets:
        lgr.critical_raise("x_background is only used with permute_sets=True.", TypeError)
    if permute_sets and x_background is None and isinstance(x, str) \
            and x.lower() in reference_lib:
        lgr.info("Fetching the background X dataset.")
        x_background = fetch_reference(x.lower(), parcellation=parcellation,
                                       hemi=parcellation_hemi, print_references=False)

    with _steps_checked():
        return colocalization(
            y=y,
            x=x, z=z,
            x_collection=x_collection,
            standardize=standardize,
            space=space,
            data_space=data_space,
            parcellation_space=parcellation_space,
            parcellation=parcellation,
            parcellation_labels=parcellation_labels,
            parcellation_hemi=parcellation_hemi,
            y_covariates=y_covariates,
            colocalization_method=colocalization_method,
            mc_method=mc_method,
            normalize_colocalizations=normalize_colocalizations,
            pooled_p=pooled_p,
            plot=plot,
            n_perm=n_perm,
            seed=seed,
            n_proc=n_proc,
            memmap_path=memmap_path,
            verbose=verbose,
            nispace_object=nispace_object,
            fetch_x_kwargs=fetch_x_kwargs,
            init_kwargs=init_kwargs,
            fit_kwargs=fit_kwargs,
            clean_y_kwargs=clean_y_kwargs,
            colocalize_kwargs={
                "xsea_aggregation_method": xsea_aggregation_method,
                "xsea": True
            } | colocalize_kwargs,
            permute_kwargs=({"what": "sets", "sets_X_background": x_background}
                            if permute_sets else {"what": "maps", "maps_which": "Y"})
                           | permute_kwargs,
            correct_p_kwargs=correct_p_kwargs,
            plot_kwargs=plot_kwargs,
        )


def group_xsea(y, design,
               x=None,
               z=None,
               x_collection=None,
               standardize="xz",
               space=None,
               data_space=None,
               parcellation_space=None,
               parcellation=_PARC_DEFAULT,
               parcellation_labels=None,
               parcellation_hemi=["L", "R"],
               colocalization_method="spearman",
               comparison_method=None,
               mc_method="fdr_bh",
               normalize_colocalizations=True,
               xsea_aggregation_method=None,
               dependent=None,
               plot_design_between=True,
               plot=True,
               n_perm=10000,
               seed=None,
               n_proc=1,
               memmap_path=None,
               verbose=True,
               nispace_object=None,
               fetch_x_kwargs=None,
               init_kwargs=None,
               fit_kwargs=None,
               clean_y_kwargs=None,
               transform_y_kwargs=None,
               colocalize_kwargs=None,
               permute_kwargs=None,
               correct_p_kwargs=None,
               plot_kwargs=None,
               paired=None):
    """Group-comparison set enrichment analysis (XSEA) workflow.

    Equivalent to :func:`group_colocalization` with X treated as sets (e.g. gene
    sets): Y is reduced to a single group-comparison effect-size map via
    :meth:`NiSpace.transform_y`, then colocalized with X sets (aggregated via
    ``xsea_aggregation_method``), with group-label permutation for p-values.
    All parameters not listed below behave exactly as in :func:`group_colocalization`
    (this function is a thin wrapper that injects ``xsea=True`` into
    ``colocalize_kwargs`` and forwards everything else unchanged).

    .. warning::
       Do not use ``mc_method="maxT"``/``"step_maxT"`` to correct across sets --
       set-level nulls narrow with set size, so the smallest sets absorb the whole
       error budget. Use ``"minP"``/``"step_minP"`` or ``"fdr_bh"`` (see
       :func:`xsea`).

    Parameters
    ----------
    y : array-like or pandas DataFrame or list
        Input Y data: one map per individual subject/observation.
    design : list, array-like, or pandas DataFrame
        Group (and, if ``dependent=True``, subject) labels. See :func:`group_colocalization`
        for the full accepted forms and validation rules.
    x : str or array-like, default=None
        Input X data, expected to carry set membership (e.g. a "set"/gene-set
        MultiIndex level). Can be a string reference dataset name or input types
        as listed for y. ``None``: ``"mRNA"`` (unless ``nispace_object`` is given).
    z : array-like or None, default=None
        Optional confound data to regress out. Can be "gm", or input types as listed for y.
    x_collection : str or None, default=None
        If x is a string reference dataset, specifies which collection to use. Defaults to
        the dataset's ``default_collection``, or its ``default_set_collection`` when set
        enrichment (XSEA) is run.
    standardize : str, default="xz"
        Which data to standardize. Can contain "x", "y", and/or "z".
    space : str or None, default=None
        Default template space for both the data images and the parcellation. Used
        to resolve ``data_space``/``parcellation_space`` when those are not given. None:
        unspecified MNI space (see :class:`~nispace.api.NiSpace`, `data_space`); MNI-to-MNI
        transforms are then never applied.
    data_space : str or None, default=None
        Template space of the input data images. Falls back to ``space`` if falsy.
    parcellation_space : str or None, default=None
        Template space of the parcellation. Falls back to ``space`` if falsy.
    parcellation : str or int, default=_PARC_DEFAULT
        Brain parcellation to use. Can be a string name or integer ID.
    parcellation_labels : array-like or None, default=None
        Optional labels for the parcellation regions.
    parcellation_hemi : list of str, default=["L", "R"]
        Hemispheres to include.
    colocalization_method : str or list, default="spearman"
        Method(s) to use for colocalization. Static default — no ``binary_y`` support
        here, same reasoning as :func:`group_colocalization`.
    comparison_method : str or None, default=None
        Formula passed to :meth:`NiSpace.transform_y` to reduce Y to a single
        group-comparison effect-size map. Defaults to ``"hedges(a,b)"`` (independent groups) or
        ``"pairedcohen(a,b)"`` (dependent). ``a`` is the smaller or alphabetically first
        group label; write the labels instead to set the direction explicitly, e.g.
        ``"hedges(patient,control)"`` (see :func:`group_colocalization`).
    mc_method : str or list, default="fdr_bh"
        Multiple-comparisons correction method(s), forwarded to :meth:`NiSpace.correct_p`.
        As for :func:`xsea`, prefer ``"minP"``/``"step_minP"`` over ``"maxT"``/
        ``"step_maxT"`` for permutation-based FWER control across sets of different sizes,
        or ``"fdr_bh"`` for very large collections.
    normalize_colocalizations : bool, default=True
        Whether to call :meth:`NiSpace.normalize_colocalizations` after correction.
    xsea_aggregation_method : str or None, default=None
        How to aggregate individual X maps within each set before colocalization.
        One of ``"mean"``, ``"median"``, ``"absmean"``, ``"absmedian"``,
        ``"weightedmean"``, ``"weightedabsmean"``. When ``None`` (the default here),
        :meth:`NiSpace.colocalize` auto-selects ``"weightedmean"`` if the fetched X
        data has a ``"weight"`` MultiIndex level, otherwise ``"mean"``. This is the
        only parameter this function adds beyond :func:`group_colocalization`'s own
        signature, injected into ``colocalize_kwargs`` together with ``xsea=True``.
    dependent : bool, default=False (``None``)
        Whether the groups are dependent, i.e. matched by subject (e.g. pre/post).
    plot_design_between : bool, default=True
        Whether to plot the between-subject design matrix (diagnostic only).
    plot : bool, default=True
        Whether to generate visualization plots.
    n_perm : int, default=10000
        Number of permutations for null distribution.
    seed : int or None, default=None
        Random seed for reproducibility.
    n_proc : int, default=1
        Number of processes for parallel computation.
    memmap_path : str, Path, True, or None, default=None
        Keep the permutation null maps on disk (``.npy`` memmap) instead of in RAM:
        a file path, or ``True`` for a new temporary file. Use it when NiSpace warns
        that the null maps take a lot of memory. Passed to
        :meth:`~nispace.NiSpace.permute`.
    verbose : bool, default=True
        Whether to print progress messages.
    nispace_object : NiSpace or None, default=None
        A NiSpace object to use instead of ``x``, ``y``, ``z`` and ``x_collection``
        (giving them as well raises ``TypeError``); fitted if it is not yet.
    fetch_x_kwargs : dict, optional
        Additional arguments for fetching X data. Since 'x' resolves to a set-grouped
        collection here, defaults to ``set_size_range=(2, None)`` (pass a different value
        here to override).
    init_kwargs : dict, optional
        Additional arguments for NiSpace initialization.
    fit_kwargs : dict, optional
        Additional arguments for ``NiSpace.fit()``.
    clean_y_kwargs : dict, optional
        Additional arguments for Y data cleaning. Auto-triggered based on ``design``
        having covariate columns.
    transform_y_kwargs : dict, optional
        Additional arguments for :meth:`NiSpace.transform_y`.
    colocalize_kwargs : dict, optional
        Additional arguments for colocalization. Pre-seeded with
        ``xsea=True``/``xsea_aggregation_method``; explicit caller keys override.
    permute_kwargs : dict, optional
        Additional arguments for permutation testing (unmodified by this function;
        ``what="groups"`` is forced by :func:`group_colocalization`).
    correct_p_kwargs : dict, optional
        Additional arguments for p-value correction.
    plot_kwargs : dict, optional
        Additional arguments for plotting.
        Each ``*_kwargs`` dict goes to its step. A key that duplicates a parameter
        of this function (e.g. ``n_perm``) or that the workflow sets itself raises
        ``TypeError``, as does a dict for a step that does not run (e.g.
        ``permute_kwargs`` with ``n_perm=0``). All dicts are checked before any data
        are loaded.
    paired : bool, optional
        Deprecated alias of ``dependent`` (renamed in 0.1.0); will be removed in 0.2.0.

    Returns
    -------
    nsp : NiSpace
        The NiSpace object containing all results; access them with
        ``nsp.get_colocalizations()``, ``nsp.get_p_values()`` etc.

    Notes
    -----
    There is no ``binary_y`` parameter here, consistent with :func:`group_colocalization`:
    :meth:`NiSpace.transform_y` (always run internally) is incompatible with binary Y,
    and group-label permutation raises for ``binary_y=True``.
    """
    _check_object_inputs("group_xsea", nispace_object, x=x, y=y, z=z, x_collection=x_collection)
    if x is None and nispace_object is None:
        x = "mRNA"
    _check_group_steps(
        "group_xsea", x, nispace_object, design,
        bool(dependent) if paired is None else bool(paired), n_perm, plot, colocalization_method,
        dict(fetch_x_kwargs=fetch_x_kwargs, init_kwargs=init_kwargs, fit_kwargs=fit_kwargs,
             clean_y_kwargs=clean_y_kwargs, transform_y_kwargs=transform_y_kwargs,
             colocalize_kwargs=colocalize_kwargs, permute_kwargs=permute_kwargs,
             correct_p_kwargs=correct_p_kwargs, plot_kwargs=plot_kwargs),
        reserved=_XSEA_RESERVED)
    with _steps_checked():
        return group_colocalization(
            y=y, design=design,
            x=x, z=z,
            x_collection=x_collection,
            standardize=standardize,
            space=space,
            data_space=data_space,
            parcellation_space=parcellation_space,
            parcellation=parcellation,
            parcellation_labels=parcellation_labels,
            parcellation_hemi=parcellation_hemi,
            colocalization_method=colocalization_method,
            comparison_method=comparison_method,
            mc_method=mc_method,
            normalize_colocalizations=normalize_colocalizations,
            dependent=dependent,
            paired=paired,
            plot_design_between=plot_design_between,
            plot=plot,
            n_perm=n_perm,
            seed=seed,
            n_proc=n_proc,
            memmap_path=memmap_path,
            verbose=verbose,
            nispace_object=nispace_object,
            fetch_x_kwargs=fetch_x_kwargs,
            init_kwargs=init_kwargs,
            fit_kwargs=fit_kwargs,
            clean_y_kwargs=clean_y_kwargs,
            transform_y_kwargs=transform_y_kwargs,
            colocalize_kwargs={"xsea": True, "xsea_aggregation_method": xsea_aggregation_method}
                              | (colocalize_kwargs or {}),
            permute_kwargs=permute_kwargs,
            correct_p_kwargs=correct_p_kwargs,
            plot_kwargs=plot_kwargs,
        )


def nimare_colocalization(y,
                          x=None,
                          z=None,
                          x_collection=None,
                          standardize="xz",
                          space=None,
                          data_space=None,
                          parcellation_space=None,
                          parcellation=_PARC_DEFAULT,
                          parcellation_labels=None,
                          parcellation_hemi=["L", "R"],
                          y_covariates=None,
                          colocalization_method=None,
                          mc_method="fdr_bh",
                          normalize_colocalizations=True,
                          pooled_p=False,
                          plot=True,
                          binary_y=False,
                          nimare_nulls=None,
                          n_perm="auto",
                          seed=None,
                          n_proc=1,
                          memmap_path=None,
                          verbose=True,
                          nispace_object=None,
                          fetch_x_kwargs=None,
                          init_kwargs=None,
                          fit_kwargs=None,
                          clean_y_kwargs=None,
                          colocalize_kwargs=None,
                          permute_kwargs=None,
                          correct_p_kwargs=None,
                          plot_kwargs=None):
    """NiMARE colocalization workflow.

    Convenience wrapper around :func:`colocalization` for Y maps derived from
    NiMARE meta-analyses (continuous ALE stat maps or binary cluster-coverage
    maps from :func:`~nispace.helpers.get_binary_cluster_map`).

    Sets the following defaults relative to :func:`colocalization`:

    * ``background_value={"y": False}`` in ``fit_kwargs`` — zero-valued voxels
      in ALE maps are meaningful (no activation there), not missing data. Scoped
      to Y only: X (and Z, if given) keep the normal ``'auto'`` background
      handling, since only Y is guaranteed to be an ALE/cluster-coverage map here.
    * ``maps_which="Y"`` in ``permute_kwargs`` when ``nimare_nulls`` is provided,
      so Y is permuted with coordinate-sampling null maps; otherwise ``"X"``

    For binary cluster maps also pass ``binary_y=True`` and
    ``colocalization_method="pearson"``.

    Parameters
    ----------
    y : NIfTI image, array-like, or list
        ALE stat map (``result.get_map("stat")``) or binary cluster-coverage map
        (from :func:`~nispace.helpers.get_binary_cluster_map`).
    x : str or array-like, default=None
        Reference X maps. Same as :func:`colocalization` (``None``: ``"PET"``).
    colocalization_method : str or list, default=None
        Colocalization method. When ``None``, defaults to ``"pearson"`` if
        ``binary_y=True`` (approximate point-biserial), otherwise ``"spearman"``.
    binary_y : bool, default=False
        Set ``True`` when Y is a binary or fractional cluster-coverage map.
        Prevents z-scoring of Y and raises warnings for ranked methods or group
        permutation. See :class:`~nispace.NiSpace` for details.
    nimare_nulls : dict or None, default=None
        Coordinate-sampling null maps from
        :func:`~nispace.helpers.null_maps_from_nimare` (uniform or, with its
        ``reporting_baseline`` argument, literature-weighted or
        database-resampled coordinate sampling). When provided, sets
        ``maps_nulls=nimare_nulls`` and ``maps_which="Y"`` in ``permute_kwargs``
        so Y is permuted with the NiMARE null distribution. Explicit entries in
        ``permute_kwargs`` take precedence. Keys must match the Y map labels (a
        single Y map and a single key are matched automatically). With the
        default ``n_perm="auto"``, the number of permutations is taken from the
        null maps; an explicit ``n_perm`` larger than the number of null maps
        raises a ``ValueError``.

    Returns
    -------
    nsp : NiSpace
        The NiSpace object containing all results.

    Notes
    -----
    All other parameters are identical to :func:`colocalization`.
    """
    _check_object_inputs("nimare_colocalization", nispace_object, x=x, y=y, z=z, x_collection=x_collection)
    if x is None and nispace_object is None:
        x = "PET"
    if colocalization_method is None:
        colocalization_method = "pearson" if binary_y else "spearman"
    _nulls_reserved = {"permute_kwargs": {"maps_nulls": "nimare_nulls"}} \
        if nimare_nulls is not None else {}
    _check_colocalization_steps(
        "nimare_colocalization", x, nispace_object, y_covariates, n_perm, plot,
        colocalization_method,
        dict(fetch_x_kwargs=fetch_x_kwargs, init_kwargs=init_kwargs, fit_kwargs=fit_kwargs,
             clean_y_kwargs=clean_y_kwargs, colocalize_kwargs=colocalize_kwargs,
             permute_kwargs=permute_kwargs, correct_p_kwargs=correct_p_kwargs,
             plot_kwargs=plot_kwargs),
        reserved=_nulls_reserved)
    init_kwargs = {} if init_kwargs is None else dict(init_kwargs)
    if binary_y:
        init_kwargs.setdefault("binary_y", True)

    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    fit_kwargs.setdefault("background_value", {"y": False})

    permute_kwargs = {} if permute_kwargs is None else dict(permute_kwargs)
    if nimare_nulls is not None:
        permute_kwargs.setdefault("maps_nulls", nimare_nulls)
        permute_kwargs.setdefault("maps_which", "Y")
    else:
        permute_kwargs.setdefault("maps_which", "X")

    with _steps_checked():
        return colocalization(
            y=y, x=x, z=z, x_collection=x_collection,
            standardize=standardize,
            space=space,
            data_space=data_space,
            parcellation_space=parcellation_space,
            parcellation=parcellation,
            parcellation_labels=parcellation_labels,
            parcellation_hemi=parcellation_hemi,
            y_covariates=y_covariates,
            colocalization_method=colocalization_method,
            mc_method=mc_method,
            normalize_colocalizations=normalize_colocalizations,
            pooled_p=pooled_p,
            plot=plot,
            n_perm=n_perm,
            seed=seed,
            n_proc=n_proc,
            memmap_path=memmap_path,
            verbose=verbose,
            nispace_object=nispace_object,
            fetch_x_kwargs=fetch_x_kwargs,
            init_kwargs=init_kwargs,
            fit_kwargs=fit_kwargs,
            clean_y_kwargs=clean_y_kwargs,
            colocalize_kwargs=colocalize_kwargs,
            permute_kwargs=permute_kwargs,
            correct_p_kwargs=correct_p_kwargs,
            plot_kwargs=plot_kwargs,
        )


def nimare_xsea(y,
                x=None,
                z=None,
                x_collection=None,
                x_background=None,
                standardize="xz",
                space=None,
                data_space=None,
                parcellation_space=None,
                parcellation=_PARC_DEFAULT,
                parcellation_labels=None,
                parcellation_hemi=["L", "R"],
                y_covariates=None,
                colocalization_method=None,
                mc_method="fdr_bh",
                normalize_colocalizations=True,
                xsea_aggregation_method=None,
                permute_sets=False,
                pooled_p=False,
                plot=True,
                binary_y=False,
                nimare_nulls=None,
                n_perm="auto",
                seed=None,
                n_proc=1,
                memmap_path=None,
                verbose=True,
                nispace_object=None,
                fetch_x_kwargs=None,
                init_kwargs=None,
                fit_kwargs=None,
                clean_y_kwargs=None,
                colocalize_kwargs=None,
                permute_kwargs=None,
                correct_p_kwargs=None,
                plot_kwargs=None):
    """NiMARE X-set enrichment analysis (XSEA) workflow.

    Convenience wrapper around :func:`xsea` for Y maps derived from NiMARE
    meta-analyses. Equivalent to :func:`nimare_colocalization` with XSEA enabled.

    Sets ``background_value={"y": False}`` in ``fit_kwargs`` (scoped to Y only --
    X/Z keep normal ``'auto'`` background handling) and routes ``nimare_nulls``
    into ``permute_kwargs``. See :func:`nimare_colocalization` for full details
    on NiMARE-specific parameters.

    Parameters
    ----------
    y : NIfTI image, array-like, or list
        ALE stat map or binary cluster-coverage map.
    x : str or array-like, default=None
        Reference X maps (gene-set collections for XSEA). ``None``: ``"mRNA"``.
    binary_y : bool, default=False
        Set ``True`` for binary or fractional cluster-coverage Y maps.
    nimare_nulls : dict or None, default=None
        Coordinate-sampling null maps from
        :func:`~nispace.helpers.null_maps_from_nimare` (uniform or, with its
        ``reporting_baseline`` argument, literature-weighted or
        database-resampled coordinate sampling). When provided, sets ``maps_nulls=nimare_nulls`` in
        ``permute_kwargs``. Keys must match the Y map labels (a single Y map
        and a single key are matched automatically). With the default
        ``n_perm="auto"``, the number of permutations is taken from the null
        maps; an explicit ``n_perm`` larger than that raises a ``ValueError``.

    Returns
    -------
    nsp : NiSpace
        The NiSpace object containing all results.

    Notes
    -----
    All other parameters are identical to :func:`xsea`.

    Unlike :func:`nimare_colocalization`, this function never touches
    ``maps_which`` — :func:`xsea` always permutes ``maps_which="Y"`` regardless of
    ``nimare_nulls``, since X is a fixed reference gene-set collection in XSEA, not
    something meaningfully permuted map-by-map. So ``nimare_nulls=None`` here does
    **not** fall back to X-permutation the way :func:`nimare_colocalization` does —
    Y is still permuted, just with freshly generated standard spatial nulls
    (the parcellation's default) instead of NiMARE coordinate-sampling nulls, which is
    functionally equivalent to a plain :func:`xsea` call.
    """
    _check_object_inputs("nimare_xsea", nispace_object, x=x, y=y, z=z, x_collection=x_collection)
    if x is None and nispace_object is None:
        x = "mRNA"
    if colocalization_method is None:
        colocalization_method = "pearson" if binary_y else ("pcr" if permute_sets else "spearman")
    _nulls_reserved = {"permute_kwargs": {"maps_nulls": "nimare_nulls"}} \
        if nimare_nulls is not None else {}
    _check_colocalization_steps(
        "nimare_xsea", x, nispace_object, y_covariates, n_perm, plot, colocalization_method,
        dict(fetch_x_kwargs=fetch_x_kwargs, init_kwargs=init_kwargs, fit_kwargs=fit_kwargs,
             clean_y_kwargs=clean_y_kwargs, colocalize_kwargs=colocalize_kwargs,
             permute_kwargs=permute_kwargs, correct_p_kwargs=correct_p_kwargs,
             plot_kwargs=plot_kwargs),
        reserved=_merge_reserved(_merge_reserved(_XSEA_RESERVED, {"permute_kwargs": {
            "what": "permute_sets", "sets_X_background": "x_background"}}), _nulls_reserved))
    init_kwargs = {} if init_kwargs is None else dict(init_kwargs)
    if binary_y:
        init_kwargs.setdefault("binary_y", True)

    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    fit_kwargs.setdefault("background_value", {"y": False})

    permute_kwargs = {} if permute_kwargs is None else dict(permute_kwargs)
    if nimare_nulls is not None:
        permute_kwargs.setdefault("maps_nulls", nimare_nulls)

    with _steps_checked():
        return xsea(
            y=y, x=x, z=z, x_collection=x_collection,
            x_background=x_background,
            standardize=standardize,
            space=space,
            data_space=data_space,
            parcellation_space=parcellation_space,
            parcellation=parcellation,
            parcellation_labels=parcellation_labels,
            parcellation_hemi=parcellation_hemi,
            y_covariates=y_covariates,
            colocalization_method=colocalization_method,
            mc_method=mc_method,
            normalize_colocalizations=normalize_colocalizations,
            xsea_aggregation_method=xsea_aggregation_method,
            permute_sets=permute_sets,
            pooled_p=pooled_p,
            plot=plot,
            n_perm=n_perm,
            seed=seed,
            n_proc=n_proc,
            memmap_path=memmap_path,
            verbose=verbose,
            nispace_object=nispace_object,
            fetch_x_kwargs=fetch_x_kwargs,
            init_kwargs=init_kwargs,
            fit_kwargs=fit_kwargs,
            clean_y_kwargs=clean_y_kwargs,
            colocalize_kwargs=colocalize_kwargs,
            permute_kwargs=permute_kwargs,
            correct_p_kwargs=correct_p_kwargs,
            plot_kwargs=plot_kwargs,
        )
