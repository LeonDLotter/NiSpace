import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

import logging
lgr = logging.getLogger(__name__)
from ..utils.utils import _check_kwargs

# plot(kind="correlation", plot_kwargs=...) keys, for close-match suggestions; which ones a
# call accepts depends on the mode (scatter vs. one line per Y row)
_CORR_PLOT_KEYS = ["ranks", "standardize", "color_by", "groups", "line_labels", "max_panels",
                   "ncols", "line", "points", "mean_line", "palette", "scatter_kws", "line_kws",
                   "mean_line_kws", "sharey", "box_aspect", "fontsize"]


def _check_corr_plot_kwargs(kwargs, mode):
    _check_kwargs(lgr, kwargs, set(), f"plot(kind='correlation', {mode}) plot_kwargs",
                  signature=_CORR_PLOT_KEYS,
                  hint="'points', 'mean_line', 'palette' and 'mean_line_kws' apply only with "
                       "several Y rows (one line per row); 'line' only to the scatter mode.")
from . import plot_layout as _layout
from ..plotting import (catplot, nullplot, nice_stats_labels, nice_stat_label, nice_target_label, print_significance,
                        _pet_map_label, _catplot_color_scale, _nullplot_opts, _null_legend_rows,
                        _NullLinesProxy, _NullLinesHandler)
import seaborn as sns


def _set_size_labels(X):
    """Set-size suffix per set of a set-indexed X: ``"$(n=k)$"`` (k maps), or ``"$(n=k/t)$"``
    when all maps of the set are PET maps (t unique targets). None if X has no sets."""
    if not isinstance(X, pd.DataFrame) or "set" not in X.index.names:
        return None
    idx = X.index.to_frame(index=False)
    map_cols = [c for c in idx.columns if c not in ("set", "weight")]
    if not map_cols:
        return None
    out = {}
    for set_name, set_idx in idx.groupby("set", sort=False):
        maps = set_idx[map_cols[0]].astype(str)
        n = maps.nunique()
        if all(all(s in m for s in ["target-", "tracer-", "pub-"]) for m in maps):
            n_targets = maps.str.extract(r"target-([^_]+)")[0].nunique()
            out[set_name] = f"$(n={n}/{n_targets})$"
        else:
            out[set_name] = f"$(n={n})$"
    return out


# plot(plot_nulls=...) styles of the null distribution in the categorical plot; True = "lines"
# with several X maps, "violins" with one
_NULL_STYLES = ("lines", "bands", "violins")
_PLANNED_PLOT_KINDS = ("polar", "nullhist", "annotated")   # plot(kind=...) planned for 0.2.0 (#95)


def _plot_categorical(colocs_df, stat, nulls_dict=None, p_df=None, pc_df=None,
                      values="coloc", mc_method=None,
                      sort_order=None,
                      annot_p=True, z_method="robust",
                      title=None, fig=None, ax=None, figsize=None,
                      kwargs=None, null_kwargs=None, clean_labels=True, rho_is_z=False,
                      set_sizes=None, null_style=None, method=None):

    # kwargs
    kwargs = {} if kwargs is None else dict(kwargs)
    null_kwargs = {} if null_kwargs is None else dict(null_kwargs)
    # the legend and colorbar follow the shared layout (core.plot_layout): of the old legend
    # options, only "plot" (show it) and kwargs={"title": ...} remain
    leg_opts = _legend_opts(kwargs.pop("legend", None), "plot_kwargs['legend']")
    null_leg_opts = _legend_opts(null_kwargs.pop("legend", None), "nullplot_kwargs['legend']")
    fontsize = _layout.base_fontsize(kwargs.pop("fontsize", None))

    # column names
    colocs_df = colocs_df.copy()
    if p_df is not None:
        p_df = p_df.copy()
    if pc_df is not None:
        pc_df = pc_df.copy()

    # apply pre-computed column sort order (positional indices)
    if sort_order is not None and colocs_df.shape[1] > 1:
        colocs_df = colocs_df.iloc[:, sort_order]
        if p_df is not None:
            p_df = p_df.iloc[:, sort_order]
        if pc_df is not None:
            pc_df = pc_df.iloc[:, sort_order]
        if nulls_dict is not None and stat in nulls_dict:
            orig_keys = list(nulls_dict[stat].keys())
            nulls_dict = dict(nulls_dict)
            nulls_dict[stat] = {orig_keys[i]: nulls_dict[stat][orig_keys[i]] for i in sort_order}
    
    # things to do for one-column results (everything with r2)
    if colocs_df.shape[1] == 1:
        colocs_df.columns = ["Combined reference maps"]
        if p_df is not None:
            p_df.columns = ["Combined reference maps"]
        if pc_df is not None:
            pc_df.columns = ["Combined reference maps"]
        
    # things to do for multi-column results
    else:
        # if labels should be cleaned:
        if clean_labels:
            
            # check if columns are multiindex 
            if isinstance(colocs_df.columns, pd.MultiIndex):
                if "map" not in colocs_df.columns.names:
                    lgr.warning("Cannot plot clean X labels without named X MultiIndex columns (minimum: 'map')!")
                if all([s in colocs_df.columns.names for s in ["set", "map"]]):   
                    #colocs_df = colocs_df[colocs_df.columns.sortlevel("set", "map")[0]]
                    X_sets = colocs_df.columns.get_level_values("set")
                    X_labels = colocs_df.columns.get_level_values("map")
                elif "set" in colocs_df.columns.names:
                    colocs_df = colocs_df[colocs_df.columns.sortlevel("set")[0]]
                    X_sets = colocs_df.columns.get_level_values("set")
                    X_labels = colocs_df.columns.copy().droplevel("set").to_flat_index()
                elif "map" in colocs_df.columns.names:
                    X_labels = colocs_df.columns.get_level_values("map")
            # if not, just use the columns
            else:
                X_labels = colocs_df.columns
                
            # check if pet labels, if yes make nice string
            # str(): labels may be non-strings (e.g. integer positions of an unnamed X index)
            if all([s in str(X_labels[0]) for s in ["target-", "tracer-", "pub-"]]):
                X_labels = [_pet_map_label(l) or l for l in X_labels]
            else:  # plain labels that are target names (e.g. "5HT2a") get the display form too
                X_labels = [nice_target_label(l) if isinstance(l, str) else l for l in X_labels]
            # check if brainmap labels, if yes make nice string
            # if all([s in X_labels[0] for s in ["domain-", "n-"]]):
            #     tmp = []
            #     for l in X_labels:
            #         l_split = l.split("_")
            #         tmp.append(f"{l_split[0].split('-')[1]} (n = {l_split[-1].split('-')[1]})")
            #     X_labels = tmp
                
        # if labels are not to be cleaned, convert potential multi-idc to string
        else:
            X_labels = colocs_df.columns.to_flat_index()

        # XSEA: set sizes after the set names, e.g. "Dopamine $(n=11/5)$"
        if set_sizes:
            X_labels = [f"{l} {set_sizes[c]}" if c in set_sizes else l
                        for l, c in zip(X_labels, colocs_df.columns)]

        # set new column names but keep the set->map assignment as indices (!)
        new_cols = [str(l) for l in X_labels]
        colocs_df.columns = new_cols
        if p_df is not None:
            p_df.columns = new_cols
        if pc_df is not None:
            pc_df.columns = new_cols
        
    # melt df
    colocs_df_melt = colocs_df \
        .assign(Y=colocs_df.index.to_flat_index()).reset_index(drop=True) \
        .melt(
            id_vars=["Y"],
            var_name="X",
            value_name=stat
        )
    
    # null data
    n_null_rows = colocs_df.shape[0]
    n_perm_null = 0
    if nulls_dict:
        tmp = []
        for c_nulls, c_colocs in zip(nulls_dict[stat].keys(), colocs_df.columns):
            null_arr = np.asarray(
                nulls_dict[stat][c_nulls] if isinstance(nulls_dict[stat], dict) else nulls_dict[stat]
            )
            # → 1D array of null permutation values; with several Y rows, the null of their
            # mean (pooled p: stored as such; per-row nulls: averaged here)
            null_vals = null_arr.mean(axis=0) if null_arr.ndim > 1 else null_arr
            n_perm_null = max(n_perm_null, int(np.isfinite(np.asarray(null_vals, float)).sum()))
            if values == "z":
                # transform to z-space using the same method as the observed z-scores
                med = np.nanmedian(null_vals)
                if z_method == "robust":
                    scale = 1.4826 * np.nanmedian(np.abs(null_vals - med))
                else:
                    scale = np.nanstd(null_vals, ddof=1)
                null_vals = (null_vals - med) / scale if scale > 0 else (null_vals - med)
            tmp.append(pd.DataFrame({"X": c_colocs, stat: null_vals}))
        nulls_df_melt = pd.concat(tmp)
    
    # default args
    if values == "z":
        stat_label = f"{nice_stat_label(stat, method)} (null-normalized Z)"
        legend_title = f"{nice_stat_label(stat, method)} (Z)"
    elif values == "p":
        stat_label = r"$-\log_{10}(p)$"
        legend_title = stat_label
    else:
        stat_label = nice_stat_label(stat, method)    # rho: ρ (Spearman) or r (Pearson)
        if stat == "rho" and rho_is_z:   # stored on the Fisher-z scale (colocalize(r_to_z=True))
            stat_label = f"$z$({stat_label})"
        legend_title = stat_label
    if title in ["", None, False]:
        title = None
    elif title == True:
        title = stat_label
    catplot_kwargs = {
        "legend": {"plot": False},          # shared legend, built at the end
        "color_how": "cont",
        "color_which": "auto",
        "sort_categories": False  # sorting is done above via sort_order
    }
    _null_note = f"{n_perm_null} permutations" + ("" if n_null_rows == 1
                                                  else f"\n(mean of {n_null_rows} Y maps)")
    nullplot_kwargs = {
        "legend": {"plot": False},
        "color_which": "Greys",
        "bands": {"alpha": 0.15, "edgealpha": 0.5, "label_prefix": "Perc. "},
        "median_line": {"label": "Median"},
        "lines": {"label": _null_note},
    }

    # one X:
    if colocs_df.shape[1] == 1:
        catplot_kwargs["categorical_axis"] = "x"
        catplot_kwargs["labels"] = {"x": "", "y": stat_label}
        nullplot_kwargs["categorical_axis"] = "x"
        null_style = null_style or "violins"

    # multiple X:
    else:
        catplot_kwargs["categorical_axis"] = "y"
        catplot_kwargs["labels"] = {"x": stat_label, "y": ""}
        nullplot_kwargs["categorical_axis"] = "y"
        null_style = null_style or "lines"

    # null display: one style on, the others off
    if null_style not in _NULL_STYLES:
        lgr.critical_raise(f"Unknown null style {null_style!r}; use one of "
                           f"{list(_NULL_STYLES)}.", ValueError)
    nullplot_kwargs["lines"]["plot"] = null_style == "lines"
    nullplot_kwargs["bands"]["plot"] = null_style == "bands"
    nullplot_kwargs["median_line"]["plot"] = null_style == "bands"
    if null_style == "bands" and colocs_df.shape[1] == 1:
        lgr.critical_raise("plot_nulls='bands' needs several X maps (the bands join them); "
                           f"with one X map use one of {[s for s in _NULL_STYLES if s != 'bands']}.",
                           ValueError)
    nullplot_kwargs["violins"] = {"plot": null_style == "violins", "label": _null_note}
    if colocs_df.shape[1] > 1:   # several X: grey outlines behind the observed values
        nullplot_kwargs["violins"]["kwargs"] = {"zorder": -200, "edgecolor": "0.4",
                                                "linewidth": 0.8}
        
    # one Y:
    if colocs_df.shape[0] == 1:
        catplot_kwargs["bars"] = {"plot": True, "label": stat_label}
        catplot_kwargs["scatters"] = {"plot": False}
        catplot_kwargs["errorbars"] = {"plot": False}
        catplot_kwargs["dots"] = {"plot": False}
        
    # multiple Y: suppress individual dot/errorbar labels — combined entry added at the end
    else:
        catplot_kwargs["dots"] = {"label": False}
        catplot_kwargs["errorbars"] = {"label": False}

    # combine with custom input 
    for k, v in kwargs.items():
        if k in catplot_kwargs and isinstance(v, dict):
            catplot_kwargs[k] = catplot_kwargs[k] | v
        else:
            catplot_kwargs[k] = v
    for k, v in (null_kwargs or {}).items():
        if isinstance(nullplot_kwargs.get(k), dict) and isinstance(v, dict):
            nullplot_kwargs[k] = nullplot_kwargs[k] | v
        else:
            nullplot_kwargs[k] = v
    
    # make sure that both have same axis orientation
    nullplot_kwargs["categorical_axis"] = catplot_kwargs["categorical_axis"]
    
    # create figure/ax
    if not (ax or fig):
        if not figsize:
            # ~0.24 in per X category on top of a small base: few categories (e.g. 3 components)
            # stay flat instead of tall relative to the width; with 1-2 categories the legend may
            # be taller than the plot (fine)
            n_elements = colocs_df.shape[1]
            figsize = (1.0 + 0.24 * n_elements, 5)
            if catplot_kwargs["categorical_axis"] != "x":
                figsize = np.flip(figsize)
        fig, ax = plt.subplots(1, figsize=figsize)
    
    # zero-line for coloc mode (passed into catplot)
    axis = catplot_kwargs["categorical_axis"]
    cont_on_y = (axis == "x")
    plot_h0line = values == "coloc" and stat in ["beta", "rho"] and cont_on_y
    plot_v0line = values == "coloc" and stat in ["beta", "rho"] and not cont_on_y

    # collect threshold specs for p mode — drawn after render with limit check
    # force=True: always draw; extend axis if the position is outside seaborn's range
    _grey = "dimgrey"
    if values == "p":
        _ref_specs = [
            {"pos": -np.log10(0.05),  "ls": ":",  "lw": 0.8, "label": "$p = .05$",  "sym": False, "force": True},
            {"pos": -np.log10(0.01),  "ls": "--", "lw": 0.8, "label": "$p = .01$",  "sym": False, "force": False},
            {"pos": -np.log10(0.001), "ls": "-.", "lw": 0.8, "label": "$p = .001$", "sym": False, "force": False},
        ]
    else:
        _ref_specs = []

    # plot
    plot = catplot(
        fig, ax, colocs_df_melt, categorical_var="X", continuous_var=stat,
        **catplot_kwargs,
        hline=dict(plot=plot_h0line),
        vline=dict(plot=plot_v0line),
    )

    if nulls_dict is not None:
        if "plot" in locals():
            nullplot_kwargs = nullplot_kwargs | {
                "labels": {
                    "x": ax.get_xlabel(),
                    "y": ax.get_ylabel(),
                }
            }
        plot = nullplot(fig, ax, nulls_df_melt, categorical_var="X", continuous_var=stat,
                        **nullplot_kwargs)

    # draw reference lines after render — forced lines extend the axis if needed
    _ref_handles, _ref_labels = [], []
    if _ref_specs:
        lims = list(ax.get_ylim() if cont_on_y else ax.get_xlim())
        set_lims = ax.set_ylim if cont_on_y else ax.set_xlim
        draw_fn = ax.axhline if cont_on_y else ax.axvline
        _labels_seen = set()
        for spec in _ref_specs:
            force = spec.get("force", False)
            positions = ([spec["pos"], -spec["pos"]] if spec.get("sym") and spec["pos"] != 0
                         else [spec["pos"]])
            for pos in positions:
                in_range = lims[0] <= pos <= lims[1]
                if in_range or force:
                    if not in_range:
                        span = lims[1] - lims[0]
                        if pos < lims[0]:
                            lims[0] = pos - 0.05 * span
                        else:
                            lims[1] = pos + 0.05 * span
                        set_lims(lims)
                    h = draw_fn(pos, color=_grey, linewidth=spec["lw"],
                                linestyle=spec["ls"], zorder=-100)
                    label = spec["label"]
                    if label and label not in _labels_seen:
                        _ref_handles.append(h)
                        _ref_labels.append(label)
                        _labels_seen.add(label)

    # significance annotations
    _sig_handles, _sig_labels = [], []
    if annot_p is not False and p_df is not None and values not in ("p",):
        if p_df.shape[0] > 1:
            lgr.warning(
                "p_df has one row per Y subject — significance annotation requires a single "
                "aggregated p-value row (set pooled_p=True or pass a pre-aggregated "
                "p_df). Skipping significance annotation."
            )
        else:
            _p_row = p_df.iloc[0]
            _q_row = pc_df.iloc[0] if pc_df is not None else None

            # align all series to current colocs_df column order (after label cleaning)
            _p_vals     = _p_row.reindex(colocs_df.columns).values
            _q_vals     = _q_row.reindex(colocs_df.columns).values if _q_row is not None else None
            _coloc_data = colocs_df.reindex(columns=colocs_df.columns).values  # (n_Y, n_X)

            _sig_handles, _sig_labels = print_significance(
                ax,
                p_values=_p_vals,
                q_values=_q_vals,
                coloc_values=_coloc_data,
                mode=annot_p,
                mc_method=mc_method,
                categorical_axis=catplot_kwargs["categorical_axis"],
            )


    # LEGEND: shared layout (core.plot_layout), as in the heatmap -------------------------------
    sections = []
    if leg_opts["plot"]:
        if colocs_df.shape[0] > 1 and (catplot_kwargs.get("dots", {}).get("plot", True)
                                        or catplot_kwargs.get("scatters", {}).get("plot", True)):
            rows = []
            if catplot_kwargs.get("dots", {}).get("plot", True):
                dot = mpl.lines.Line2D([], [], marker="o", linestyle="none", color="k",
                                       markerfacecolor=(1, 1, 1, 0.8), markeredgewidth=1,
                                       markersize=5)
                ci = mpl.lines.Line2D([], [], color="k", linewidth=1)
                rows.append(((dot, ci) if catplot_kwargs.get("errorbars", {}).get("plot", True)
                             else dot, f"Mean of {colocs_df.shape[0]} Y maps"
                             + ("\n(95% CI)" if catplot_kwargs.get("errorbars", {}).get("plot", True)
                                else "")))
            if catplot_kwargs.get("scatters", {}).get("plot", True):
                rows.append((mpl.lines.Line2D([], [], marker="o", linestyle="none", color="0.5",
                                              alpha=0.5, markeredgewidth=0, markersize=4),
                             "Single Y maps"))
            sections.append(("Observed", rows, False))
        if nulls_dict is not None and null_leg_opts["plot"]:
            _no = {k: nullplot_kwargs.get(k) for k in ("lines", "bands", "median_line", "violins")}
            rows = _null_legend_rows(*_nullplot_opts(**_no),
                                     color_which=nullplot_kwargs.get("color_which", "Greys"),
                                     quantiles_below_median=nullplot_kwargs.get(
                                         "quantiles_below_median", (0.01, 0.05, 0.25)))
            if null_style == "bands":     # the note on its own line, the rows are percentiles
                rows = [(None, _null_note)] + rows
            sections.append((null_leg_opts["title"] or "Null distribution", rows, False))
        sig_rows = list(zip(_sig_handles, _sig_labels)) + list(zip(_ref_handles, _ref_labels))
        if sig_rows:
            sections.append(("Significance", sig_rows, False))

        # colorbar: the colour scale of the observed values (as catplot resolves it)
        _limits = dict(catplot_kwargs.get("limits") or {})
        color_var, cmap_name, crange = _catplot_color_scale(
            colocs_df_melt, "X", stat, catplot_kwargs.get("color_how", "cont"),
            catplot_kwargs.get("color_which", "auto"), catplot_kwargs.get("color_center"),
            _limits.get("color"))
        cmap = norm = None
        if color_var == stat and crange is not None:
            cmap = sns.color_palette(cmap_name, as_cmap=True)
            norm = mpl.colors.Normalize(*crange)
        _layout.side_legend(ax, sections, fontsize, cmap=cmap, norm=norm,
                            colorbar_label=leg_opts["title"] or legend_title,
                            handler_map={tuple: HandlerTuple(ndivide=1, pad=0),
                                         _NullLinesProxy: _NullLinesHandler()})

    _layout.style_axes(ax, fontsize, title)
    return fig, ax, plot


def _legend_opts(opts, where):
    """Legend options of the categorical plot: {"plot": bool, "title": str or None}."""
    opts = {} if opts is None else dict(opts)
    hint = ("The legend follows the layout shared with the heatmap; it accepts only 'plot' and "
            "kwargs={'title': ...}.")
    _check_kwargs(lgr, opts, {"plot", "kwargs"}, where, hint=hint)
    kw = dict(opts.get("kwargs") or {})
    _check_kwargs(lgr, kw, {"title"}, f"{where}['kwargs']", hint=hint)
    return {"plot": opts.get("plot", True), "title": kw.get("title")}


    return fig, ax, plot



# HEATMAP ==========================================================================================

# plot(kind="heatmap", plot_kwargs=...) keys
_HEATMAP_PLOT_KEYS = {"encoding", "transpose", "cmap", "vmin", "vmax", "center", "cell",
                      "colorbar_label", "mask", "xlabel_rotation", "fontsize", "colorbar_kwargs",
                      "symbol_kwargs", "group_kwargs"}


def _heatmap_value_label(method, stat, values, rho_is_z):
    """Colour-scale label; the same wording as the categorical plot for the same values. The
    heatmap shows rho back-transformed (tanh), so its label is the plain correlation label."""
    base = nice_stats_labels(method) if stat == "rho" else nice_stats_labels(stat)
    if values == "z":
        return f"{base} (null-normalized Z)"
    return base


def _plot_heatmap(colocs_df, stat, method, p_df=None, pc_df=None, z_df=None,
                  values="coloc", mc_method=None, annot_p=True, title=None, ax=None,
                  figsize=None, kwargs=None, rho_is_z=False, set_sizes=None, xsea=False):
    """Heatmap of one stored result (Y rows x X columns): X maps on rows, Y maps on columns.

    colour = colocalization (rho back-transformed with tanh if stored as Fisher z) or Z;
    size = abs(Z) of each cell against its own null (`z_df`, if given, ``values="coloc"``);
    symbols ☆/★ from `p_df` / `pc_df` per cell. A pooled p-value (one row for several Y rows)
    tests each X map, not each cell: then the X labels are marked (bold + ★, or ☆) instead."""
    from ..plotting import heatmap
    kwargs = {} if kwargs is None else dict(kwargs)
    _check_kwargs(lgr, kwargs, _HEATMAP_PLOT_KEYS, "plot(kind='heatmap') plot_kwargs")
    transpose = kwargs.pop("transpose", False)

    back = (lambda a: np.tanh(a)) if (stat == "rho" and rho_is_z and values == "coloc") \
        else (lambda a: a)
    data = back(colocs_df.astype(float))
    n_y = data.shape[0]

    # p-values: per cell, or pooled (one row per X for several Y rows)
    pooled = p_df is not None and p_df.shape[0] == 1 and n_y > 1
    p_cell = None if (p_df is None or pooled) else p_df.reindex_like(data)
    pc_cell = None if (pc_df is None or pooled or p_cell is None) else pc_df.reindex_like(data)
    if annot_p is False:
        p_cell = pc_cell = None
    z_cell = None
    if values == "coloc" and z_df is not None and z_df.shape == data.shape:
        z_cell = z_df.reindex_like(data).astype(float)

    # labels: X (cleaned as in the categorical plot, XSEA set sizes), Y (cleaned map IDs)
    x_idx = data.columns
    if xsea:
        x_lab = [f"{l} {set_sizes[l]}" if set_sizes and l in set_sizes else str(l) for l in x_idx]
        x_groups = None
    else:
        x_lab = _clean_map_labels(x_idx)
        x_groups = (list(x_idx.get_level_values("set"))
                    if isinstance(x_idx, pd.MultiIndex) and "set" in x_idx.names else None)
    y_lab = _clean_map_labels(data.index)

    # pooled p: mark the X labels (the test is per X map, not per cell)
    if pooled and annot_p is not False:
        pv = np.asarray(p_df, float).ravel()
        pcv = None if pc_df is None else np.asarray(pc_df, float).ravel()
        for i in range(len(x_lab)):
            if pcv is not None and pcv[i] < 0.05:
                x_lab[i] = f"{x_lab[i]} ★"
            elif pv[i] < 0.05:
                x_lab[i] = f"{x_lab[i]} ☆"

    # orientation: X on rows (default) or columns
    def _o(df):
        return None if df is None else (df.values if transpose else df.values.T)
    rows_lab, cols_lab = (y_lab, x_lab) if transpose else (x_lab, y_lab)
    groups = {"col_groups" if transpose else "row_groups": x_groups} if x_groups else {}

    encoding = kwargs.pop("encoding", "auto")
    if encoding == "auto":
        encoding = "z" if z_cell is not None else ("tiers" if p_cell is not None else None)
    cell = kwargs.pop("cell", "auto")
    if encoding == "z" and z_cell is None:
        lgr.critical_raise("encoding='z' needs null distributions (permute() with map or group "
                           "nulls; PaSTA has none).", ValueError)
    if encoding == "tiers" and p_cell is None:
        lgr.critical_raise("encoding='tiers' needs per-cell p-values (permute(), not pooled_p).",
                           ValueError)

    res = heatmap(
        _o(data), ax=ax, p=_o(p_cell), pc=_o(pc_cell), z=_o(z_cell), encoding=encoding,
        mc_method=mc_method, xticklabels=cols_lab, yticklabels=rows_lab,
        colorbar_label=kwargs.pop("colorbar_label",
                                  _heatmap_value_label(method, stat, values, rho_is_z)),
        cell=cell, figsize=figsize, **groups, **kwargs)
    # pooled-significant X labels in bold, as in the categorical plot
    if pooled and annot_p is not False:
        ticks = res.ax.get_xticklabels() if transpose else res.ax.get_yticklabels()
        for t in ticks:
            if t.get_text().endswith("★"):
                t.set_fontweight("bold")
    if title:
        _layout.set_title(res.ax, title, _layout.base_fontsize(kwargs.get("fontsize")))
    return res.fig, res.ax, res


# CORRELATION (SCATTER) PLOT =======================================================================

_COMPARTMENT_COLORS = {"Cortex": "#4C72B0", "Subcortex": "#DD8452"}


def _key_value_label(lab, drop=("pub",)):
    """Readable form of a BIDS-like 'key-value_key-value' map ID: the first value (upper case
    for a short diagnosis, 'dx'), the other values in brackets; `drop` keys and 'age-allages'
    left out. E.g. 'dx-bd_age-adult_pub-hibar2018' -> 'BD (adult)'. None if `lab` is not of
    that form."""
    parts = [p.split("-", 1) for p in lab.split("_")]
    if len(parts) < 2 or not all(len(p) == 2 and p[0] and p[1] for p in parts):
        return None
    d = dict(parts)
    keys = [k for k in d if k not in drop and not (k == "age" and d[k] == "allages")]
    if not keys:
        return None
    first = d[keys[0]]
    if keys[0] == "dx" and len(first) <= 5:
        first = first.upper()
    elif first.islower():
        first = first.capitalize()
    rest = [d[k] for k in keys[1:]]
    return f"{first} ({', '.join(rest)})" if rest else first


def _clean_map_label(label):
    """Readable map label: PET IDs 'target-D23_tracer-flb457_n-55_..._pub-sandiego2015' -> 'D23
    (Sandiego2015, n=55)' (same convention as the categorical plot); other 'key-value' IDs ->
    first value + the others in brackets (:func:`_key_value_label`); else the label itself."""
    lab = str(label[-1] if isinstance(label, tuple) else label)
    return _pet_map_label(lab) or _key_value_label(lab) or nice_target_label(lab)


def _clean_map_labels(labels):
    """:func:`_clean_map_label` for a list of maps, kept unique: where cleaning would merge
    distinct maps (e.g. 'feature-evolexpansion_pub-hill2010' and '..._pub-xu2020'), their
    publication stays in the label ('Evolexpansion (hill2010)'); if still not unique, the raw
    IDs are used."""
    labels = list(labels)
    raw = [str(l[-1] if isinstance(l, tuple) else l) for l in labels]
    out = [_clean_map_label(l) for l in labels]
    counts = pd.Series(out).value_counts()
    out = [(_key_value_label(r, drop=()) or r) if counts[o] > 1 else o for r, o in zip(raw, out)]
    return out if len(set(out)) == len(out) else raw


def _wrap_label(label):
    """Two-line version of a map label: the bracket part on the second line."""
    s = str(label)
    return s.replace(" $(", "\n$(", 1) if " $(" in s else s.replace(" (", "\n(", 1)


def _format_p(p):
    return f"{p:.0e}".replace("e-0", "e-") if p < 0.001 else f"{p:.3f}"


# line spacing of wrapped (two-line) panel titles and x labels, e.g. "MOR\n(Kantonen2020, ...)"
_LABEL_LINESPACING = 1.4


def _suptitle(fig, title, fontsize=None):
    """Figure title, left-aligned at the shared title size, with some distance to the panel
    titles below (constrained layout reserves the space of the trailing empty line)."""
    fs = _layout.base_fontsize(fontsize)
    fig.suptitle(f"{title}\n", linespacing=0.9, x=0.01, ha="left",
                 fontsize=fs * _layout.TITLE_SCALE)


def _correlation_panels(n, fig, ax, figsize, ncols, sharey, box_aspect=1, multiline=False):
    """n panels: the given axes, or a new grid (unused cells hidden). `box_aspect`: height/width
    of each panel's plot box (default 1: square; None: free). `multiline`: panel labels wrap to
    two lines -> more height per row. Returns (fig, axes, ncols)."""
    if ax is not None:
        axes = np.atleast_1d(ax).ravel()
        if len(axes) < n:
            lgr.critical_raise(f"Got {len(axes)} axes for {n} X maps.", ValueError)
        if box_aspect is not None:
            for a in axes[:n]:
                a.set_box_aspect(box_aspect)
        return (fig if fig is not None else axes[0].figure), axes, None
    ncols = ncols or min(n, 4)
    nrows = int(np.ceil(n / ncols))
    if figsize is None:
        # compact: text and markers read larger; a wrapped label line adds height per row
        if n == 1:  # a single panel reads too small at the grid cell size
            figsize = (3.8, 3.65 if multiline else 3.25)
        else:
            figsize = (2.8 * ncols, (3.05 if multiline else 2.65) * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                             sharey=sharey, constrained_layout=True)
    try:  # a bit more room between panels than the constrained-layout default (0.02)
        fig.get_layout_engine().set(wspace=0.08, hspace=0.1)
    except AttributeError:  # matplotlib < 3.6
        pass
    axes = axes.ravel()
    for a in axes[n:]:
        a.axis("off")
    if box_aspect is not None:
        for a in axes[:n]:
            a.set_box_aspect(box_aspect)
    return fig, axes, ncols


def _panels_legend(fig, axes, n, ncols, own_grid, title, fontsize, handler_map=None):
    """Legend of the panels (handles of the last used panel) in the shared layout
    (core.plot_layout): one titled section right of the panel grid, top-aligned with its
    first row (next to the last panel for axes passed by the caller)."""
    handles, labels = axes[n - 1].get_legend_handles_labels()
    if not handles:
        return None
    anchor = axes[min(n, ncols) - 1] if own_grid and ncols else axes[n - 1]
    _, leg = _layout.side_legend(anchor, [(title, list(zip(handles, labels)), False)], fontsize,
                                 handler_map=handler_map)
    if own_grid and leg is not None:
        # own figure: wider by the legend, so that the (constrained) layout keeps the panel
        # size instead of shrinking the panels to make room for it
        try:
            renderer = fig.canvas.get_renderer()
            fig.set_figwidth(fig.get_figwidth() + leg.get_window_extent(renderer).width / fig.dpi
                             + 0.3)
        except Exception:   # no renderer (unusual backends): the layout makes room instead
            pass
    return leg


def _plot_correlation(x_vals, y_vals, x_labels, y_label, r_values, stat_label,
                      p_values=None, groups=None, x_axis_label=None,
                      y_axis_label=None, title=None, fig=None, ax=None, figsize=None,
                      ncols=None, line=True, kwargs=None):
    """Parcel-wise scatter of one Y row against one or more X maps (one panel per X map).

    x_vals : (n_x, n_parcels) array; y_vals : (n_parcels,) or (n_x, n_parcels) array (partial
    residuals differ per X map). NaN parcels are dropped per panel. r_values: one value per X map;
    p_values: list of (label, values per X map), one annotation line each (NaN skipped). groups : (n_parcels,) labels used for point colours
    ("Cortex"/"Subcortex" use the compartment colours). Returns (fig, axes).
    """
    kwargs = {} if kwargs is None else dict(kwargs)
    scatter_kws = dict(s=12, alpha=0.5, linewidths=0)
    scatter_kws.update(kwargs.pop("scatter_kws", {}))
    line_kws = dict(color="black", lw=1.2)
    line_kws.update(kwargs.pop("line_kws", {}))
    sharey, box_aspect = kwargs.pop("sharey", True), kwargs.pop("box_aspect", 1)
    fontsize = _layout.base_fontsize(kwargs.pop("fontsize", None))
    _check_corr_plot_kwargs(kwargs, "scatter")

    x_vals = np.atleast_2d(np.asarray(x_vals, dtype=float))
    y_vals = np.asarray(y_vals, dtype=float)
    if y_vals.ndim == 1:
        y_vals = np.tile(y_vals, (x_vals.shape[0], 1))
    n = x_vals.shape[0]

    fig, axes, ncols = _correlation_panels(n, fig, ax, figsize, ncols, sharey, box_aspect,
                                           any(" (" in str(l) or " $(" in str(l) for l in x_labels))

    groups = None if groups is None else np.asarray(groups)
    for i in range(n):
        a = axes[i]
        xv, yv = x_vals[i], y_vals[i]
        keep = np.isfinite(xv) & np.isfinite(yv)
        if groups is not None:
            for g in pd.unique(groups[keep]):
                sel = keep & (groups == g)
                a.scatter(xv[sel], yv[sel], color=_COMPARTMENT_COLORS.get(g), label=str(g),
                          **scatter_kws)
        else:
            a.scatter(xv[keep], yv[keep], color="#4C72B0", **scatter_kws)
        if line and keep.sum() > 2:
            b1, b0 = np.polyfit(xv[keep], yv[keep], 1)
            xs = np.array([xv[keep].min(), xv[keep].max()])
            a.plot(xs, b0 + b1 * xs, **line_kws)
        txt = f"{stat_label} = {r_values[i]:.2f}"
        for p_lab, p_val in (p_values or []):
            if np.isfinite(p_val[i]):
                txt += f"\n{p_lab} = {_format_p(p_val[i])}"
        # annotation in the corner the regression line leaves free
        right = r_values[i] < 0
        a.text(0.97 if right else 0.03, 0.97, txt, transform=a.transAxes, va="top",
               ha="right" if right else "left", fontsize=fontsize * _layout.ENTRY_SCALE,
               bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.8))
        # "MOR (Kantonen2020, n = 204)" -> two lines: compact panels would let labels collide
        a.set_xlabel(x_axis_label or _wrap_label(x_labels[i]),
                     linespacing=_LABEL_LINESPACING)
        if n > 1 and x_axis_label:  # "MOR (Kantonen2020, n = 204)" -> two lines, as the x labels
            a.set_title(_wrap_label(x_labels[i]), fontsize=fontsize, loc="left",
                        linespacing=_LABEL_LINESPACING)
        if i % (len(axes) if ax is not None else (ncols or 1)) == 0 or ax is not None:
            a.set_ylabel(y_axis_label or y_label)
        a.spines[["top", "right"]].set_visible(False)
        _layout.style_axes(a, fontsize)
    if groups is not None:  # outside the data area: points fill all of it
        _panels_legend(fig, axes, n, ncols, ax is None, "Parcels", fontsize)
    if title:
        _suptitle(fig, title, fontsize)
    return fig, axes[:n]


def _fisher_mean(r):
    """Mean of correlations on the Fisher-z scale (never average raw correlations)."""
    r = np.clip(np.asarray(r, dtype=float), -0.999999, 0.999999)
    return float(np.tanh(np.nanmean(np.arctanh(r))))


# line mode: up to this many Y rows, each line gets its own colour and legend entry by default
# (tab20: distinct colours up to 20)
_LINE_LABEL_MAX_MAPS = 20


def _row_colors(n, palette=None, labels=None):
    """One colour per row: palette (list or dict by label), else tab10 / tab20 / viridis."""
    if isinstance(palette, dict):
        return [palette.get(l, palette.get(str(l))) for l in labels]
    if palette is not None:
        return [palette[i % len(palette)] for i in range(n)]
    if n <= 10:
        return [plt.get_cmap("tab10")(i) for i in range(n)]
    if n <= 20:
        return [plt.get_cmap("tab20")(i) for i in range(n)]
    return [plt.get_cmap("viridis")(v) for v in np.linspace(0, 0.95, n)]


def _plot_correlation_lines(x_vals, y_vals, r_values, x_labels, stat_label, groups=None,
                            row_labels=None, x_axis_label=None, y_axis_label=None, title=None,
                            fig=None, ax=None, figsize=None, ncols=None, points=False,
                            mean_line=True, standardized=True, kwargs=None):
    """One regression line per Y row against one or more X maps (one panel per X map).

    x_vals, y_vals : (n_x, n_y, n_parcels) arrays of the plotted values (NaN parcels dropped
    per line). r_values : (n_x, n_y) correlations of the colocalization method, summarized
    (Fisher-z mean) in the corner annotation.

    row_labels : (n_y,) labels -> one colour and legend entry per line, plus one overall mean
    line (black, dashed). Else groups : (n_y,) labels colouring the lines, with a bold mean
    line and mean correlation per group. Mean lines use the Fisher-z mean slope if
    `standardized` (the slope is then a correlation), else the mean slope and intercept.
    Returns (fig, axes).
    """
    kwargs = {} if kwargs is None else dict(kwargs)
    by_row = row_labels is not None
    line_kws = dict(lw=1.2, alpha=0.9) if by_row else dict(lw=0.8, alpha=0.35)
    line_kws.update(kwargs.pop("line_kws", {}))
    mean_kws = dict(lw=2.5, color="black", ls="--") if by_row else dict(lw=2.5)
    mean_kws.update(kwargs.pop("mean_line_kws", {}))
    scatter_kws = dict(s=4, alpha=0.15, linewidths=0)
    scatter_kws.update(kwargs.pop("scatter_kws", {}))
    palette = kwargs.pop("palette", None)
    sharey, box_aspect = kwargs.pop("sharey", True), kwargs.pop("box_aspect", 1)
    fontsize = _layout.base_fontsize(kwargs.pop("fontsize", None))
    _check_corr_plot_kwargs(kwargs, "lines")

    x_vals = np.asarray(x_vals, dtype=float)
    y_vals = np.asarray(y_vals, dtype=float)
    r_values = np.asarray(r_values, dtype=float)
    n, n_y = x_vals.shape[:2]
    if by_row:
        # every row its own "group": its colour, its legend entry; one overall mean
        row_labels = [str(l) for l in row_labels]
        row_colors = _row_colors(n_y, palette, row_labels)
        sets = [(None, np.arange(n_y))]
    else:
        if groups is None:
            groups = np.full(n_y, None, dtype=object)
        groups = np.asarray(groups, dtype=object)
        labels = list(pd.unique(groups))
        if palette is None:
            colors = {g: ("#4C72B0" if g is None else f"C{i}") for i, g in enumerate(labels)}
        elif isinstance(palette, dict):
            colors = {g: palette.get(g, palette.get(str(g))) for g in labels}
        else:
            colors = {g: palette[i % len(palette)] for i, g in enumerate(labels)}
        sets = [(g, np.flatnonzero(groups == g) if g is not None else np.arange(n_y))
                for g in labels]

    fig, axes, ncols = _correlation_panels(n, fig, ax, figsize, ncols, sharey, box_aspect,
                                           any(" (" in str(l) or " $(" in str(l) for l in x_labels))
    for i in range(n):
        a = axes[i]
        txt = []
        for g, sel in sets:
            slopes, icepts, x_lo, x_hi = [], [], [], []
            for j in sel:
                xv, yv = x_vals[i, j], y_vals[i, j]
                keep = np.isfinite(xv) & np.isfinite(yv)
                if keep.sum() < 3:
                    continue
                color = row_colors[j] if by_row else colors[g]
                if points:
                    a.scatter(xv[keep], yv[keep], color=color, **scatter_kws)
                b1, b0 = np.polyfit(xv[keep], yv[keep], 1)
                xs = np.array([xv[keep].min(), xv[keep].max()])
                a.plot(xs, b0 + b1 * xs, color=color,
                       label=(row_labels[j] if by_row and i == n - 1 else None), **line_kws)
                slopes.append(b1); icepts.append(b0)
                x_lo.append(xs[0]); x_hi.append(xs[1])
            if mean_line and slopes:
                b1 = _fisher_mean(slopes) if standardized else float(np.mean(slopes))
                b0 = 0.0 if standardized else float(np.mean(icepts))
                xs = np.array([min(x_lo), max(x_hi)])
                if by_row:
                    lab, kws = ("Mean" if i == n - 1 else None), mean_kws
                else:
                    lab = None if g is None else f"{g} (n = {len(slopes)})"
                    kws = dict(mean_kws, color=colors[g])
                a.plot(xs, b0 + b1 * xs, label=lab, **kws)
            name = "mean " if g is None else f"{g}: mean "
            txt.append(f"{name}{stat_label} = {_fisher_mean(r_values[i, sel]):.2f}")
        right = _fisher_mean(r_values[i]) < 0
        a.text(0.97 if right else 0.03, 0.97, "\n".join(txt), transform=a.transAxes, va="top",
               ha="right" if right else "left", fontsize=fontsize * _layout.ENTRY_SCALE,
               bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.8))
        a.set_xlabel(x_axis_label or _wrap_label(x_labels[i]),
                     linespacing=_LABEL_LINESPACING)
        if n > 1 and x_axis_label:  # "MOR (Kantonen2020, n = 204)" -> two lines, as the x labels
            a.set_title(_wrap_label(x_labels[i]), fontsize=fontsize, loc="left",
                        linespacing=_LABEL_LINESPACING)
        if i % (len(axes) if ax is not None else (ncols or 1)) == 0 or ax is not None:
            a.set_ylabel(y_axis_label or "Y")
        a.spines[["top", "right"]].set_visible(False)
        _layout.style_axes(a, fontsize)
    if by_row or (labels != [None] and mean_line):
        _panels_legend(fig, axes, n, ncols, ax is None, "Y maps" if by_row else "Group means",
                       fontsize)
    if title:
        _suptitle(fig, title, fontsize)
    return fig, axes[:n]
