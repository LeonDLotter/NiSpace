import inspect
from collections import namedtuple
import matplotlib as mpl        
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import pandas as pd
import numpy as np
import seaborn as sns
import seaborn.objects as sno
from nilearn.plotting import view_surf as view_surf_nilearn
from nilearn.plotting import plot_surf_stat_map, plot_surf_contours, plot_glass_brain, plot_stat_map
from nilearn.image import new_img_like
from neuromaps import images

import logging
lgr = logging.getLogger(__name__)


# seaborn.objects Plot.label()/limit() accept any variable name and ignore unknown ones
_PLOT_LABEL_KEYS = frozenset({"x", "y", "color", "title", "legend"})
_PLOT_LIMIT_KEYS = frozenset({"x", "y", "color"})


def _merge_opts(name, defaults, user, allowed=None):
    """`defaults` updated with the user's option dict `user`; keys outside `defaults` (or
    `allowed`) raise TypeError instead of being ignored."""
    from .utils.utils import _check_kwargs
    user = {} if user is None else dict(user)
    _check_kwargs(lgr, user, set(defaults) if allowed is None else set(allowed),
                  f"'{name}' options")
    return defaults | user
from .utils.utils import vect_to_vol_arr, set_log, apply_mni_mask
from .datasets import fetch_parcellation, fetch_template, parcellation_lib, template_lib
from .core.constants import _SPACE_DEFAULT_VOL
from .core import plot_layout as _layout
from .core.plot_layout import p_label as _p_label
from ._patches import apply_surface_plot_patches
apply_surface_plot_patches()


def _math_italic(text):
    """`text` in italic math text, with math-text special characters escaped. "-" becomes a
    Unicode hyphen (U+2010), as in _p_label()."""
    text = str(text).replace("\\", "/")
    for ch in "_$%#&{}":
        text = text.replace(ch, "\\" + ch)
    for ch in "^~-":
        text = text.replace(ch, "‐")
    text = text.replace(" ", r"\ ")
    return rf"$\mathit{{{text}}}$"


def _z_regression_label(regress_x, regress_y, zy_matched=False, z_names=(), max_names=3):
    """One title line describing a Z regression, e.g. "Z regressed from X and Y (gm, si)" with
    the Z names in italics, or the number of Z maps if there are more than `max_names`. None if
    nothing was regressed."""
    sides = " and ".join(s for s, on in (("X", regress_x), ("Y", regress_y)) if on)
    if not sides:
        return None
    z_names = list(z_names)
    if zy_matched or len(z_names) > max_names or not z_names:
        detail = f"({len(z_names)} maps)" if z_names else ""
    else:
        detail = "(" + ", ".join(_math_italic(n) for n in z_names) + ")"
    return " ".join(p for p in ("Y-matched Z" if zy_matched else "Z", "regressed from", sides,
                                detail) if p)


def nice_stats_labels(string, add_dollars=True):
    """Map an internal stat/method name (e.g. "pearson", "cohen") to a nicely
    formatted display label (e.g. "Pearson's r"), optionally wrapped in
    matplotlib math-text dollar signs (ρ as \\rho). Unrecognized strings are returned as-is.
    The statistic "rho" is the correlation of either method: :func:`nice_stat_label` gives its
    symbol for a method (ρ for Spearman, r for Pearson).
    """
    replace_dict = {
        "r2": "R^2",
        "R2": "R^2",
        "beta": "Beta",
        "spearman": "Spearman's ρ",
        "pearson": "Pearson's r",
        "mi": "Mutual Information",
        "mlr": "MLR",
        "slr": "SLR",
        "pls": "PLS",
        "pcr": "PCR",
        "dominance": "Dominance Analysis",
        "individual": "Individual R^2",
        "total": "Total R^2",
        "relative": "Relative R^2",
        "ridge": "Ridge",
        "lasso": "Lasso",
        "elasticnet": "ElasticNet",
        "meandiff": "Mean Difference",
        "elemdiff": "Elementwise Difference",
        "zscore": "Z score",
        "pairedcohen": "Paired Cohen's d",
        "pairedhedges": "Paired Hedges' g",
        "cohen": "Cohen's d",
        "hedges": "Hedges' g",
        "psc": "PSC",
        "md": "MD",
        "rho": "ρ",
        "ci": "95% CI",
        "mean": "Mean",
        "median": "Median",
        "sd": "SD",
        "std": "STD",
        "groups": "Groups",
        "sets": "Sets",
        "xmaps": "X maps",
        "ymaps": "Y maps",
        "xymaps": "X and Y maps"
    }
    result = replace_dict.get(string, string)
    if add_dollars:
        return "$" + result.replace(' ', r'\ ').replace("ρ", r"\rho") + "$"
    return result


def nice_stat_label(stat, method=None, add_dollars=True):
    """Display label of a stored statistic: for "rho", the correlation symbol of `method`
    (r for "pearson", else ρ); other statistics as :func:`nice_stats_labels`."""
    if stat == "rho" and method == "pearson":
        return "$r$" if add_dollars else "r"
    return nice_stats_labels(stat, add_dollars)


# Display labels for PET target names (matplotlib math text). Exact-name lookup only: names not
# listed here (mGluR5, rCPS, SV2A, COX1, CMRglu, ...) are already in their usual style and stay.
_TARGET_LABELS = {
    "GABAa": r"GABA$_\mathrm{A}$",
    "GABAa5": r"GABA$_\mathrm{A}$ α5",
    "5HT1a": r"5HT$_\mathrm{1A}$",
    "5HT1b": r"5HT$_\mathrm{1B}$",
    "5HT2a": r"5HT$_\mathrm{2A}$",
    "5HT4": r"5HT$_\mathrm{4}$",
    "5HT6": r"5HT$_\mathrm{6}$",
    "D1": r"D$_\mathrm{1}$",
    "D23": r"D$_\mathrm{2/3}$",
    "M1": r"M$_\mathrm{1}$",
    "H3": r"H$_\mathrm{3}$",
    "CB1": r"CB$_\mathrm{1}$",
    "A4B2": r"α$_\mathrm{4}$β$_\mathrm{2}$",
}
# Greek letters are plain Unicode text, not math: math text ignores the font weight, so only
# text letters turn bold with the rest of a label (math subscripts: see _bold_math()).


def _bold_math(label):
    """Bold version of a label's math subscripts (``_\\mathrm{...}`` -> ``_\\mathbf{...}``), for
    labels drawn in bold: math text does not follow the font weight. Other math (e.g. the
    "$(...)$" brackets of map and set labels) stays regular."""
    return str(label).replace(r"_\mathrm{", r"_\mathbf{")


def _pet_map_label(name):
    """Display label for a PET map ID: 'target-D23_tracer-flb457_n-55_..._pub-sandiego2015' ->
    'D$_\\mathrm{2/3}$ $(\\mathrm{Sandiego2015},\\ n=55)$' (bracket in math text, so it stays
    regular when the label is bold). None if `name` is not a PET map ID."""
    s = str(name)
    if not all(k in s for k in ("target-", "tracer-", "pub-")):
        return None
    parts = dict(p.split("-", 1) for p in s.split("_") if "-" in p)
    try:
        pub = parts["pub"].capitalize()
        return (f"{nice_target_label(parts['target'])} "
                rf"$(\mathrm{{{pub}}},\ n={parts.get('n', '?')})$")
    except KeyError:
        return None


def nice_target_label(name):
    """Display label for a PET target name (e.g. "GABAa" -> GABA_A, "5HT1a" -> 5HT_1A,
    "D23" -> D_2/3, as math text); any other string is returned unchanged."""
    return _TARGET_LABELS.get(str(name), str(name))


def hide_empty_axes(axes):
    """Turn off any axes in a 2D array of subplot axes that were never drawn
    into (i.e. still at matplotlib's default (0, 1, 0, 1) data limits)."""
    [ax.axis("off") for ax in axes.ravel() if ax.axis() == (0.0, 1.0, 0.0, 1.0)]


def colors_from_values(values, palette_name):
    """Map a numeric array to RGB colors from a seaborn palette, linearly
    normalizing *values* to [0, 1] before indexing into the palette."""
    # normalize the values to range [0, 1]
    normalized = (values - min(values)) / (max(values) - min(values))
    # convert to indices
    indices = np.round(normalized * (len(values) - 1)).astype(np.int32)
    # use the indices to get the colors
    palette = sns.color_palette(palette_name, len(values))
    return np.array(palette).take(indices, axis=0)


def move_legend_fig_to_ax(fig, ax, loc, bbox_to_anchor=None, no_legend_error=False, **kwargs):
        """Move a figure-level legend (as produced by ``seaborn.objects.Plot``)
        onto a specific axes, merging it with any existing axes-level legend.

        Workaround for `seaborn.objects` always attaching legends to the figure;
        copied from GitHub user thuiop,
        https://github.com/mwaskom/seaborn/issues/3247#issuecomment-1420731692.
        """
        # copied from GitHub user thuiop
        # https://github.com/mwaskom/seaborn/issues/3247#issuecomment-1420731692

        if hasattr(fig, "legends"):
            if len(fig.legends) > 0:
            
                old_fig_legend = fig.legends[-1]
                old_fig_boxes = old_fig_legend.get_children()[0].get_children()
                
                if ax.legend_:
                    old_ax_legend = ax.legend_
                    old_ax_boxes = old_ax_legend.get_children()[0].get_children()
                

                legend_kws = inspect.signature(mpl.legend.Legend).parameters
                props = {
                    k: v for k, v in old_fig_legend.properties().items() if k in legend_kws
                }

                props.pop("bbox_to_anchor")
                title = props.pop("title")
                if "title" in kwargs:
                    title.set_text(kwargs.pop("title"))
                title_kwargs = {k: v for k, v in kwargs.items() if k.startswith("title_")}
                for key, val in title_kwargs.items():
                    title.set(**{key[6:]: val})
                    kwargs.pop(key)
                kwargs.setdefault("frameon", old_fig_legend.legendPatch.get_visible())

                # Remove the old legend and create the new one
                props.update(kwargs)
                fig.legends = []
                new_legend = ax.legend(
                    [], [], loc=loc, bbox_to_anchor=bbox_to_anchor, **props
                )
                new_legend.get_children()[0].get_children().extend(old_fig_boxes)
                
                if "old_ax_legend" in locals():
                    new_legend.get_children()[0].get_children().extend(old_ax_boxes)

        else:
            if no_legend_error:
                raise ValueError("Figure has no legend attached.")
            else:
                pass
            

def linewidth_from_data_units(linewidth, axis, reference='x'):
    """
    Convert a linewidth in data units to linewidth in points.

    Parameters
    ----------
    linewidth: float
        Linewidth in data units of the respective reference-axis
    axis: matplotlib axis
        The axis which is used to extract the relevant transformation
        data (data limits and size must not change afterwards)
    reference: string
        The axis that is taken as a reference for the data width.
        Possible values: 'x' and 'y'. Defaults to 'x'.

    Returns
    -------
    linewidth: float
        Linewidth in points
    """
    fig = axis.get_figure()
    if reference == 'x':
        length = fig.bbox_inches.width * axis.get_position().width
        value_range = np.diff(axis.get_xlim())
    elif reference == 'y':
        length = fig.bbox_inches.height * axis.get_position().height
        value_range = np.diff(axis.get_ylim())
    # Convert length to points
    length *= 72
    # Scale linewidth to value range
    return linewidth * (length / value_range)


def print_significance(ax, p_values, q_values=None, coloc_values=None,
                       mode=True, mc_method=None,
                       symbols=("☆", "★"), symbol_size=12, text_size=8,
                       pad_frac=0.02, bold_labels=True, categorical_axis="y"):
    """Annotate a categorical axis plot with significance markers or p-value text.

    Parameters
    ----------
    mode : True / "stars" / "text" / "both" / False
        True/"stars": draw ☆/★ symbols. "text": the uncorrected p-value as a number where
        p < 0.05 (corrected significance: bold category label). "both": both.
    mc_method : str or None
        Name of the MC correction method, used for legend labels.

    Returns
    -------
    (handles, labels) : lists for legend integration (the shared layout of
        :mod:`nispace.core.plot_layout`); a handle None is a text-only row.
    """
    if mode is False:
        return [], []

    mode = "stars" if mode is True else mode
    p_values = np.array(p_values).flatten()
    q_values = p_values if q_values is None else np.array(q_values).flatten()
    has_q = not np.array_equal(p_values, q_values)

    # continuous axis direction
    cont_on_x = (categorical_axis == "y")  # bars extend horizontally
    get_lim = ax.get_xlim if cont_on_x else ax.get_ylim
    set_lim = ax.set_xlim if cont_on_x else ax.set_ylim

    # coloc_values: 1D (means) for bar mode, 2D (n_Y × n_X) for scatter/point mode
    _cv = np.atleast_2d(np.array(coloc_values, dtype=float))  # always (n_Y, n_X)
    col_means = np.nanmean(_cv, axis=0)

    # For multi-Y: position annotations at the 95% CI edge rather than the mean
    # so markers don't overlap with errorbars.  Single-Y: CI == mean, so this is a no-op.
    if _cv.shape[0] > 1:
        from scipy import stats as _stats
        n_valid = np.sum(~np.isnan(_cv), axis=0).astype(float)
        se = np.nanstd(_cv, ddof=1, axis=0) / np.sqrt(np.maximum(n_valid, 1))
        t_crit = _stats.t.ppf(0.975, df=np.maximum(n_valid - 1, 1))
        ci_margin = t_crit * se
        col_ci_upper = col_means + ci_margin
        col_ci_lower = col_means - ci_margin
    else:
        col_ci_upper = col_means
        col_ci_lower = col_means

    span = get_lim()[1] - get_lim()[0]
    pad = pad_frac * span

    # tick label objects — one per X element (categorical axis)
    labs = ax.get_yticklabels() if categorical_axis == "y" else ax.get_xticklabels()

    # build lookup maps aligned to tick order
    col_means_map    = {}
    col_ci_upper_map = {}
    col_ci_lower_map = {}
    p_map = {}
    q_map = {}
    for i, lab in enumerate(labs):
        if i < len(col_means):
            col_means_map[lab.get_text()]    = col_means[i]
            col_ci_upper_map[lab.get_text()] = col_ci_upper[i]
            col_ci_lower_map[lab.get_text()] = col_ci_lower[i]
            p_map[lab.get_text()] = p_values[i]
            q_map[lab.get_text()] = q_values[i]

    def _fmt_p(pval):
        return "< 0.001" if pval < 0.001 else f"{pval:.3f}"

    handles, labels_out = [], []

    # --- pass 1: collect annotations and apply label weights ---
    _to_draw = []  # (cat_coord, pos, mean, ha, ann_str, size)
    _n_total  = sum(1 for txt in (lab.get_text() for lab in labs) if txt in p_map)
    _n_p_sig  = sum(1 for txt in p_map if p_map[txt] < 0.05)
    _n_q_sig  = sum(1 for txt in q_map if q_map[txt] < 0.05) if has_q else 0
    _any_open   = False  # any ☆ drawn
    _any_filled = False  # any ★ drawn
    _any_text   = False  # any number drawn
    _bold_math_texts = {}  # label text -> its bold-math version (significant labels with math)

    _mc_str = f"p_{mc_method}" if mc_method else "p_corrected"
    _q_str = f"{_n_q_sig}/{_n_total} {_mc_str} < 0.05" if has_q else f"0/{_n_total} {_mc_str} < 0.05 (no correction applied)"
    lgr.info(
        f"Significance annotation: {_n_p_sig}/{_n_total} p_uncorrected < 0.05, {_q_str}"
    )

    for lab in labs:
        txt = lab.get_text()
        if txt not in p_map:
            continue

        p = p_map[txt]
        q = q_map[txt]
        mean     = col_means_map[txt]
        ci_upper = col_ci_upper_map[txt]
        ci_lower = col_ci_lower_map[txt]

        # bold tick label — only for MC-corrected significance
        if bold_labels:
            _bold = has_q and q < 0.05
            lab.set_weight("bold" if _bold else "normal")
            if _bold and r"_\mathrm{" in txt:
                _bold_math_texts[txt] = _bold_math(txt)

        ann_parts = []
        if mode in ("stars", "both"):
            if has_q and q < 0.05:
                ann_parts.append(symbols[1])
                _any_filled = True
            elif p < 0.05:
                ann_parts.append(symbols[0])
                _any_open = True
        if mode in ("text", "both") and p < 0.05:
            ann_parts.append(_fmt_p(p))  # always uncorrected (corrected: bold label / ★)
            _any_text = True
        if not ann_parts:
            continue

        # anchor at CI edge (for multi-Y) or mean (for single-Y / bar mode)
        anchor = ci_upper if mean >= 0 else ci_lower
        pos = anchor + pad if mean >= 0 else anchor - pad
        ha = "left" if mean >= 0 else "right"
        l_pos = lab.get_position()
        cat_coord = l_pos[0] if categorical_axis == "x" else l_pos[1]
        size = symbol_size if mode == "stars" else text_size
        _to_draw.append((cat_coord, pos, mean, ha, " ".join(ann_parts), size))

    # --- axis limit expansion ---
    # seaborn auto-margins are ~5% of data range; stars need 4×pad to reliably
    # exceed that; text strings are wider so use 8×pad for text/both modes
    _exp = (8 if mode in ("text", "both") else 4) * pad
    if _to_draw:
        curr = list(get_lim())
        for _, pos, mean, *_ in _to_draw:
            if mean >= 0:
                curr[1] = max(curr[1], pos + _exp)
            else:
                curr[0] = min(curr[0], pos - _exp)
        set_lim(curr)

    # --- pass 2: draw ---
    for cat_coord, pos, mean, ha, ann_str, size in _to_draw:
        if cont_on_x:
            ax.text(pos, cat_coord, ann_str, ha=ha, va="center", size=size, clip_on=False)
        else:
            ax.text(cat_coord, pos, ann_str, ha="center",
                    va="bottom" if mean >= 0 else "top", size=size, clip_on=False)

    # bold labels: math text ignores the font weight -> bold math in the label text itself
    # (set via set_*ticks, which re-creates the tick labels, so the weights are re-applied)
    if _bold_math_texts:
        _weights = [lab.get_weight() for lab in labs]
        _texts = [_bold_math_texts.get(lab.get_text(), lab.get_text()) for lab in labs]
        _set_ticks = ax.set_yticks if categorical_axis == "y" else ax.set_xticks
        _get_ticks = ax.get_yticks if categorical_axis == "y" else ax.get_xticks
        _set_ticks(_get_ticks(), _texts)
        _new_labs = ax.get_yticklabels() if categorical_axis == "y" else ax.get_xticklabels()
        for lab, w in zip(_new_labs, _weights):
            lab.set_weight(w)

    # legend rows: the shared wording (core.plot_layout.significance_rows), ★ first
    _star_size = symbol_size * 0.75
    if mode in ("stars", "both"):
        for sym, lab in _layout.significance_rows(_any_filled, _any_open, has_q, mc_method):
            handles.append(mpl.lines.Line2D(
                [], [], linestyle="none",
                marker=f"${symbols[_layout.SIG_SYMBOLS.index(sym)]}$",
                markersize=_star_size, markeredgewidth=0.1, color="k"))
            labels_out.append(lab)
    if mode in ("text", "both") and _any_text:   # text-only rows (handle None)
        handles.append(None)
        labels_out.append("Numbers: $p$ < 0.05" + (" (uncorr.)" if has_q else ""))
        if mode == "text" and bold_labels and has_q and np.any(q_values < 0.05):
            handles.append(None)
            labels_out.append(f"Bold label: {_layout.p_label(mc_method)} < 0.05")

    return handles, labels_out


def pivot_brainspan_result(brainspan_vector):
    """Reshape a length-80 BrainSpan result Series (index formatted as
    "stage-region") into a stage x region pivot table for plotting."""
    if brainspan_vector.shape != (80,):
        raise ValueError(f"brainspan_vector must have shape (80,), not shape {brainspan_vector.shape}.")
    elif not isinstance(brainspan_vector, pd.Series):
        raise ValueError(f"brainspan_vector must be a pandas Series, not a {type(brainspan_vector)}.")
    return (
        brainspan_vector.to_frame()
        .assign(stage=lambda x: x.index.str.split("-").str[0], 
                region=lambda x: x.index.str.split("-").str[1])
        .assign(stage=lambda x: pd.Categorical(x.stage, x.stage.unique()), 
                region=lambda x: pd.Categorical(x.region, x.region.unique()))
        .pivot_table(index="stage", columns="region", values=brainspan_vector.name, observed=False)
    )



def _catplot_color_scale(data_long, categorical_var, continuous_var, color_how, color_which,
                         color_center, color_limits=None):
    """Colour scale of catplot: (colour variable, colormap/palette name, data range). For
    `color_how="continuous"`, "auto" is "icefire" centred at 0 if the data cross zero, else
    "inferno"; `color_limits` (lower, upper; None keeps the data limit) overrides the range."""
    data_range = None
    if not color_how:
        return None, color_which, None
    if color_how.lower().startswith("cont") and data_long.shape[0] > 1:
        data_min, data_max = data_long[continuous_var].min(), data_long[continuous_var].max()
        if color_which == "auto":
            if (data_min > 0 and data_max < 0) or (data_min < 0 and data_max > 0):
                color_which = "icefire"
                color_center = True
            else:
                color_which = "inferno"
        if color_center:
            r = np.max(np.abs([data_min, data_max]))
            data_range = (-r, r)
        else:
            data_range = (data_min, data_max)
        if color_limits is not None:
            data_range = tuple(lim if lim is not None else d
                               for lim, d in zip(color_limits, data_range))
        return continuous_var, color_which, data_range
    if color_how.lower().startswith("cat"):
        return categorical_var, "Spectral", None
    return None, color_which, None


def catplot(fig, ax, data_long, categorical_var="variable", continuous_var="value", group_var=None,
            categorical_axis="x", sort_categories=False, category_order=None,
            color_how="continuous", color_which="auto", color_center=None,
            labels=None,
            limits=None,
            bars=None,
            violins=None,
            scatters=None,
            dots=None,
            errorbars=None,
            hline=None,
            vline=None,
            hlines=None,
            vlines=None,
            legend=None
            ):
    """Draw a categorical plot combining any mix of bars, violins, scatter
    points, summary dots, and errorbars, built on top of `seaborn.objects`.

    Values along ``continuous_var`` are shown per level of ``categorical_var``
    (optionally further split by ``group_var``), with automatic coloring by
    either the continuous variable (diverging colormap if data cross zero,
    sequential otherwise) or the categorical variable.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Parent figure, needed to relocate the legend onto `ax` after plotting.
    ax : matplotlib.axes.Axes
        Axes to draw into.
    data_long : pandas.DataFrame
        Long-format data with at least the columns named by `categorical_var`
        and `continuous_var` (and `group_var` if given).
    categorical_var, continuous_var : str, default "variable", "value"
        Column names for the categorical grouping variable and the plotted
        continuous values.
    group_var : str, optional
        Column name for an additional grouping/dodge variable (e.g. for
        side-by-side sub-categories within each `categorical_var` level).
    categorical_axis : {"x", "y"}, default "x"
        Which plot axis carries the categorical variable; the other axis
        carries `continuous_var`.
    sort_categories : False or {"mean", "median"}, default False
        If truthy, sort categories by their mean/median `continuous_var`
        value (descending). Ignored if `category_order` is given.
    category_order : list, optional
        Explicit category order; takes precedence over `sort_categories`.
    color_how : {"continuous", "categorical", False}, default "continuous"
        Whether to color elements by `continuous_var` (per-point color scale),
        by `categorical_var` (discrete "Spectral" palette), or not at all.
    color_which : "auto" or str, default "auto"
        Colormap/palette name. For `color_how="continuous"`, "auto" resolves
        to "icefire" (diverging) if the data cross zero, else "inferno".
    color_center : bool, optional
        For continuous coloring, force the color scale to be centered at 0
        (symmetric limits). Auto-enabled when `color_which="auto"` picks the
        diverging colormap.
    labels : dict, optional
        Forwarded to `Plot.label()` (e.g. ``{"x": "...", "y": "...", "color": "..."}``).
    limits : dict, optional
        Forwarded to `Plot.limit()`; a "color" key sets explicit color-scale
        limits and is popped out before the rest is passed through.
    bars, violins, scatters, dots, errorbars : dict, optional
        Per-layer options, each merged over its own defaults via
        ``defaults | user_dict`` (so only overridden keys need to be passed).
        Common keys: ``"plot"`` (bool, whether to draw the layer), ``"label"``
        (bool or str, legend label; ``True`` auto-derives one from the layer's
        aggregation method), ``"kwargs"`` (dict forwarded to the underlying
        matplotlib/seaborn artist). `bars`/`dots`/`errorbars` also take
        ``"agg_method"`` (e.g. "mean", "ci"); layers with a `group_var` split
        also take ``"dodge_width"``.
    hline, vline : dict, optional
        Single reference line at one or more fixed positions
        (keys: ``"plot"``, ``"y"``/``"x"``, ``"color"``, ``"linewidth"``,
        ``"linestyle"``, ``"zorder"``, ``"kwargs"``).
    hlines, vlines : list of dict, optional
        Multiple independently styled reference lines; each dict supports
        ``"y"``/``"x"``, ``"color"``, ``"linewidth"``, ``"linestyle"``,
        ``"zorder"``, and ``"label"`` (added to the axes legend if given).
    legend : dict, optional
        Legend placement/formatting (keys: ``"plot"``, ``"loc"``,
        ``"bbox_to_anchor"``, ``"nice_labels"`` (apply
        :func:`nice_stats_labels` to auto-derived labels), ``"kwargs"``).

    Returns
    -------
    seaborn.objects.Plot
        The finalized, already-rendered `Plot` object.
    """
    # defaults, overwrite with user input
    bars = _merge_opts("bars", dict(
        plot=False, label=True,
        width=0.5, agg_method="mean", dodge_width=0.5, 
        kwargs={"zorder": 10, "ec": "k", "lw": 0.7}
    ), bars)
    violins = _merge_opts("violins", dict(
        plot=False, label=False,
        kwargs={"zorder": 20, "density_norm": "width", "cut": 0, "inner": "quart",
                "fill": False, "edgecolor": "k", "linewidth": 0.7}
    ), violins)
    scatters = _merge_opts("scatters", dict(
        plot=True, label=False,
        size="auto", jitter_width=0.5, dodge_width=0.5,
        kwargs={"zorder": 30, "linewidth": 0.2, "alpha": 0.2}
    ), scatters) 
    dots = _merge_opts("dots", dict(
        plot=True, label=True,
        agg_method="mean", size=7, color="k", dodge_width=0.5, 
        kwargs={"zorder": 90, "facecolor": (1,1,1,0.8), "lw": 1}
    ), dots)
    errorbars = _merge_opts("errorbars", dict(
        plot=True, label=True,
        agg_method="ci", dodge_width=0.5, color="k", 
        kwargs={"zorder": 100}
    ), errorbars)
    hline = _merge_opts("hline", dict(
        plot=False, y=[0], color="k", linewidth=1, linestyle="--", zorder=-100, kwargs={}
    ), hline)
    vline = _merge_opts("vline", dict(
        plot=False, x=[0], color="k", linewidth=1, linestyle="--", zorder=-100, kwargs={}
    ), vline)
    legend = _merge_opts("legend", dict(
        plot=True,
        loc="center left",
        bbox_to_anchor=(1.03, 0.5),   # a small gap between plot and legend
        nice_labels=True,
        kwargs={}
    ), legend)
    labels = _merge_opts("labels", {}, labels, allowed=_PLOT_LABEL_KEYS)
    limits = _merge_opts("limits", {}, limits, allowed=_PLOT_LIMIT_KEYS)
    
    # orientation    
    if categorical_axis == "x":
        xy = dict(x=categorical_var, y=continuous_var)
    elif categorical_axis == "y":
        xy = dict(y=categorical_var, x=continuous_var)
    else:
        raise ValueError("categorical_axis must be 'x' or 'y'!")
    
    # sort
    if sort_categories and (len(data_long[categorical_var].unique()) > 1) and not category_order:
        if sort_categories not in ["mean", "median"]:
            sort_categories = "mean"  
        category_order = data_long[[categorical_var, continuous_var]] \
            .groupby(categorical_var).apply(sort_categories) \
            .sort_values(continuous_var, ascending=False) \
            .index.to_list()
            
    if category_order:
        data_long[categorical_var] = pd.Categorical(data_long[categorical_var], category_order, ordered=True)
        
    # color by continuous variable
    color_var, color_which, data_range = _catplot_color_scale(
        data_long, categorical_var, continuous_var, color_how, color_which, color_center,
        limits.pop("color", None))

    # label handler
    def handle_label(label, agg_method=None):
        if not label:
            return None
        elif label == True:
            return agg_method if not legend["nice_labels"] else nice_stats_labels(agg_method, False)
        else:
            return label
    
    ## PLOT OBJECT
    plot = sno.Plot(data=data_long, **xy, fill=group_var)
    
    ## SCATTER
    if scatters["plot"] and data_long.shape[0] > 1:
        if scatters["size"] == "auto":
            n_max = data_long.groupby(categorical_var, observed=False).count().max().values[0]
            n_cat = len(data_long[categorical_var].unique())
            scatters["size"] = max(1.5, min(5, 5 / (0.1 * n_max**0.5) / ((0.3 * n_cat**0.5) if n_cat > 1 else 1)))
        plot = plot.add(
            sno.Dots(pointsize=scatters["size"], artist_kws=scatters["kwargs"]), 
            sno.Jitter(x=scatters["jitter_width"] if categorical_axis == "x" else None,
                       y=scatters["jitter_width"] if categorical_axis == "y" else None),
            *(sno.Dodge(gap=scatters["dodge_width"])) if group_var else (),
            color=color_var,
            label=handle_label(scatters["label"]),
            legend=False if color_var==categorical_var else True
        )
        
    ## VIOLINS
    if violins["plot"] and data_long.shape[0] > 1:
        sns.violinplot(
            data=data_long, **xy, hue=group_var,   
            label=handle_label(violins["label"]),
            **violins["kwargs"]         
        )
        
    ## BARS
    if bars["plot"]:
        if not color_var:
            plot = plot.add(
                sno.Bar(width=bars["width"], artist_kws=bars["kwargs"]), 
                sno.Agg(func=bars["agg_method"]),
                *(sno.Dodge(gap=bars["dodge_width"])) if group_var else (),
                label=handle_label(bars["label"], bars["agg_method"])
            )
        else:
            tmp = data_long[[categorical_var, continuous_var]] \
                .groupby(categorical_var, observed=False).apply(bars["agg_method"])
            plot = plot.add(
                sno.Bar(width=bars["width"], artist_kws=bars["kwargs"]), 
                data=tmp,
                **xy,
                color=color_var,
                legend=False if color_var==categorical_var else True,
                label=None
            )
        
    ## DOTS
    if dots["plot"]:
        plot = plot.add(
            sno.Dots(pointsize=dots["size"], color=dots["color"], artist_kws=dots["kwargs"]), 
            sno.Agg(func=dots["agg_method"]),
            *(sno.Dodge(gap=dots["dodge_width"])) if group_var else (),
            label=handle_label(dots["label"], dots["agg_method"])
        )
    
    ## ERRORBARS
    if errorbars["plot"] and data_long.shape[0] > 1:
        plot = plot.add( 
            sno.Range(color=errorbars["color"], artist_kws=errorbars["kwargs"]), 
            sno.Est(errorbar=errorbars["agg_method"]),
            *(sno.Dodge(gap=errorbars["dodge_width"])) if group_var else (),
            label=handle_label(errorbars["label"], errorbars["agg_method"])
        )
        
    ## HORIZONTAL AND VERTICAL LINES
    for hvline, xy in zip([hline, vline], ["y", "x"]):
        if hvline["plot"]:
            if isinstance(hvline[xy], (int, float)):
                hvline[xy] = [hvline[xy]]
            for hvline_xy in hvline[xy]:
                kws = dict(c=hvline["color"], lw=hvline["linewidth"], ls=hvline["linestyle"],
                           zorder=hvline["zorder"],
                           **hvline["kwargs"])
                if xy == "y":
                    ax.axhline(hvline_xy, **kws)
                else:
                    ax.axvline(hvline_xy, **kws)

    ## MULTI-STYLE REFERENCE LINES (hlines / vlines — list of per-line dicts)
    _ref_handles, _ref_labels = [], []
    for specs, draw_fn in [(hlines, ax.axhline), (vlines, ax.axvline)]:
        if not specs:
            continue
        for spec in specs:
            pos = spec.get("y", spec.get("x", 0))
            kws = dict(
                color=spec.get("color", "dimgrey"),
                linewidth=spec.get("linewidth", 1),
                linestyle=spec.get("linestyle", "--"),
                zorder=spec.get("zorder", -100),
            )
            h = draw_fn(pos, **kws)
            label = spec.get("label")
            if label:
                _ref_handles.append(h)
                _ref_labels.append(label)
    if _ref_handles:
        ax.legend(handles=_ref_handles, labels=_ref_labels)

    ## LIMITS
    plot = plot.limit(**limits)
                   
    ## COLOR
    if color_var == continuous_var:
        plot = plot.scale(
            color=sno.Continuous(color_which, norm=data_range)
        )
    elif color_var == categorical_var:
        plot = plot.scale(
            color=sno.Nominal(color_which)
        )
        
    ## FINALIZE
    plot = plot.label(**labels).on(ax).plot()

    ## LEGEND
    if legend["plot"]:
        move_legend_fig_to_ax(fig, ax, loc=legend["loc"], bbox_to_anchor=legend["bbox_to_anchor"],
                              **legend["kwargs"])
    elif fig.legends:
        fig.legends.pop()

    return plot


class _NullLinesProxy(mpl.lines.Line2D):
    """Legend handle standing for the null lines (drawn by _NullLinesHandler)."""

    def __init__(self, color="0.4", linewidth=0.6):
        super().__init__([], [], color=color, linewidth=linewidth)


class _NullLinesHandler(mpl.legend_handler.HandlerBase):
    """Legend handle for the null lines: a few thin vertical lines whose opacity follows a
    bell shape, like a stretch of the drawn null."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize,
                       trans):
        from matplotlib.collections import LineCollection
        n = 11
        xs = np.linspace(-xdescent, -xdescent + width, n)
        alphas = 0.15 + 0.75 * np.exp(-0.5 * (np.linspace(-2, 2, n)) ** 2)
        rgba = np.tile(mpl.colors.to_rgba(orig_handle.get_color()), (n, 1))
        rgba[:, 3] = alphas * (1.0 if orig_handle.get_alpha() is None else orig_handle.get_alpha())
        y0, y1 = -ydescent, -ydescent + height
        lc = LineCollection([[(x_, y0), (x_, y1)] for x_ in xs], colors=rgba,
                            linewidths=orig_handle.get_linewidth(), transform=trans)
        return [lc]


def _prepend_legend_entry(ax, handle, label, handler_map, legend_opts):
    """Put one entry first in the axes legend, before the boxes of the existing legend (which
    move_legend_fig_to_ax builds from boxes, so its handles cannot be re-collected)."""
    leg = ax.get_legend()
    if leg is None:
        ax.legend([handle], [label], loc=legend_opts["loc"],
                  bbox_to_anchor=legend_opts["bbox_to_anchor"], handler_map=handler_map,
                  **legend_opts["kwargs"])
        return
    old_boxes = leg.get_children()[0].get_children()[:]
    leg_kwargs = {"title": leg.get_title().get_text(), "loc": leg._loc,
                  "handler_map": handler_map, "frameon": leg.get_frame_on()}
    if leg._bbox_to_anchor is not None:
        pts = leg._bbox_to_anchor._bbox.get_points()
        leg_kwargs["bbox_to_anchor"] = tuple(pts[np.max(np.abs(pts), axis=1).argmax()])
    new_leg = ax.legend([handle], [label], **leg_kwargs)
    new_leg.get_children()[0].get_children().extend(old_boxes)


def _null_lines_alpha(n_values, alpha):
    """Opacity of one null value: `alpha` if a number; "auto" = 40 / n, within 0.03-0.35, so a
    null of few permutations shows as few separate lines and a large null as a fine texture."""
    if alpha == "auto":
        return float(np.clip(40 / max(n_values, 1), 0.03, 0.35))
    return float(alpha)


def _draw_null_lines(ax, data_long, categorical_var, continuous_var, categorical_axis, cats,
                     opts):
    """Draw each null value as a thin line across its category (see nullplot, `lines`). Values
    are binned on one grid of `n_bins` bins over the range of all null values; a bin holding n
    values draws one line with the opacity of n overlapping lines, 1 - (1 - a)^n. There are
    never more lines than null values."""
    from matplotlib.collections import LineCollection
    cat_ax = ax.xaxis if categorical_axis == "x" else ax.yaxis
    new_units = cat_ax.units is None
    if new_units:
        cat_ax.update_units(np.array([str(c) for c in cats]))
    values = pd.to_numeric(data_long[continuous_var], errors="coerce").to_numpy(float)
    finite = np.isfinite(values)
    if not finite.any():
        return None
    lo, hi = np.min(values[finite]), np.max(values[finite])
    n_bins = int(opts["n_bins"])
    if n_bins < 1:
        lgr.critical_raise(f"'lines' option 'n_bins' must be >= 1, got {n_bins}.", ValueError)
    width = (hi - lo) / n_bins
    rgb = mpl.colors.to_rgb(opts["color"])
    h = opts["height"] / 2
    segs, cols = [], []
    for c in cats:
        v = pd.to_numeric(data_long.loc[data_long[categorical_var] == c, continuous_var],
                          errors="coerce").to_numpy(float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        a = _null_lines_alpha(v.size, opts["alpha"])
        idx = (np.clip(((v - lo) / width).astype(int), 0, n_bins - 1) if width > 0
               else np.zeros(v.size, int))
        bins, counts = np.unique(idx, return_counts=True)
        pos_c = lo + (bins + 0.5) * width if width > 0 else np.full(bins.size, lo)
        pos_cat = float(cat_ax.convert_units(str(c)))
        for p_, n_ in zip(pos_c, counts):
            seg = [(p_, pos_cat - h), (p_, pos_cat + h)]
            segs.append(seg if categorical_axis == "y" else [s[::-1] for s in seg])
            cols.append((*rgb, 1 - (1 - a) ** n_))
    lc = LineCollection(segs, colors=cols, linewidths=opts["linewidth"], gid="nispace-null-lines",
                        **({"zorder": -200} | opts["kwargs"]))
    ax.add_collection(lc, autolim=False)
    # the continuous axis covers all null values, the categorical axis all categories
    span = hi - lo if hi > lo else 1.0
    get_c = ax.get_xlim if categorical_axis == "y" else ax.get_ylim
    set_c = ax.set_xlim if categorical_axis == "y" else ax.set_ylim
    if new_units and not ax.has_data():
        set_c(lo - 0.05 * span, hi + 0.05 * span)
    else:
        c0, c1 = get_c()
        flip = c0 > c1
        c_lo, c_hi = min(c0, c1), max(c0, c1)
        c_lo, c_hi = min(c_lo, lo - 0.02 * span), max(c_hi, hi + 0.02 * span)
        set_c((c_hi, c_lo) if flip else (c_lo, c_hi))
    if new_units:
        k = len(cats)
        if categorical_axis == "y":
            ax.set_ylim(k - 0.5, -0.5)
        else:
            ax.set_xlim(-0.5, k - 0.5)
    return lc


def _nullplot_opts(lines=None, bands=None, median_line=None, violins=None):
    """nullplot's display options merged over their defaults (unknown keys raise TypeError)."""
    lines = _merge_opts("lines", dict(
        plot=True, label="Null values", color="0.4", alpha="auto", linewidth=0.6, height=0.7,
        n_bins=1000, kwargs={}
    ), lines)
    bands = _merge_opts("bands", dict(
        plot=False, label=True, label_prefix="Null percentile ",
        alpha=0.1,
        edgewidth=1,
        edgestyle="-",
        edgealpha=0.3,
        kwargs={"zorder": -200}
    ), bands)
    median_line = _merge_opts("median_line", dict(
        plot=False, label="Null percentile 50",
        alpha=0.6,
        kwargs={"zorder": -150}
    ), median_line)
    violins = _merge_opts("violins", dict(
        plot=False, label="Null distribution",
        kwargs={}
    ), violins)
    violins["kwargs"] = {"zorder": 100, "density_norm": "width", "cut": 0, "inner": "quart",
                         "fill": False, "edgecolor": "k", "linewidth": 1} | violins["kwargs"]
    return lines, bands, median_line, violins


def _null_band_colors(color_which, n):
    """Colours of the n nested percentile bands and (last) the median line."""
    if color_which:
        try:
            return sns.color_palette(color_which, n + 1)
        except (KeyError, ValueError):
            return [color_which] * (n + 1)
    return ["0.3"] * (n + 1)


def _null_legend_rows(lines, bands, median_line, violins, color_which="viridis_r",
                      quantiles_below_median=(0.01, 0.05, 0.25)):
    """Legend rows [(handle, label), ...] of the null display drawn with these (merged)
    options: the lines, the percentile bands with the median, or the violins."""
    rows = []
    if lines["plot"] and lines["label"]:
        rows.append((_NullLinesProxy(lines["color"], lines["linewidth"]), lines["label"]))
    if bands["plot"]:
        q = sorted(quantiles_below_median)
        colors = _null_band_colors(color_which, len(q))
        for c, qq in zip(colors, q):
            rows.append((mpl.patches.Patch(facecolor=mpl.colors.to_rgba(c, bands["alpha"]),
                                           edgecolor=mpl.colors.to_rgba(c, bands["edgealpha"]),
                                           linewidth=bands["edgewidth"]),
                         f"{bands['label_prefix']}{qq * 100:g}–{(1 - qq) * 100:g}"))
        if median_line["plot"] and median_line["label"]:
            rows.append((mpl.lines.Line2D([], [], color=colors[-1], alpha=median_line["alpha"]),
                         median_line["label"]))
    if violins["plot"] and violins["label"]:
        vk = violins["kwargs"]
        rows.append((mpl.patches.Patch(facecolor="none", edgecolor=vk.get("edgecolor", "k"),
                                       linewidth=vk.get("linewidth", 1)), violins["label"]))
    return rows


def nullplot(fig, ax, data_long, categorical_var="variable", continuous_var="value",
             categorical_axis="x", category_order=None,
             color_which="viridis_r",
             quantiles_below_median=[0.01, 0.05, 0.25],
             lines=None,
             bands=None,
             median_line=None,
             violins=None,
             labels=None,
             limits=None,
             legend=None
             ):
    """Draw a null distribution per level of `categorical_var`: by default each null value as
    a thin line across its category; optionally shaded percentile bands with a median line,
    or violins.

    The default display (`lines`) shows the null values themselves, without smoothing: a
    bimodal or skewed null stays visible, and a null of few permutations shows as few
    separate lines. The values are binned on one grid of ``n_bins`` bins over the range of all
    null values (independent of the number of permutations and of the figure size); a bin
    with n values draws one line with the opacity of n overlapping lines. So there are never
    more lines than null values.

    The percentile bands (`bands`, `median_line`; built on `seaborn.objects`) join the
    categories into one band: the empirical quantiles of `continuous_var` at
    `quantiles_below_median` and their mirror image above the median, drawn as nested
    translucent bands with the median as a solid line.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Parent figure, needed to relocate the legend onto `ax` after plotting.
    ax : matplotlib.axes.Axes
        Axes to draw into.
    data_long : pandas.DataFrame
        Long-format data with at least the columns named by `categorical_var`
        and `continuous_var`.
    categorical_var, continuous_var : str, default "variable", "value"
        Column names for the categorical grouping variable and the null
        values plotted along the continuous axis.
    categorical_axis : {"x", "y"}, default "x"
        Which plot axis carries the categorical variable; the other axis
        carries `continuous_var`.
    category_order : list, optional
        Explicit category order.
    color_which : str or None, default "viridis_r"
        Palette used to color the nested bands (one color per quantile pair)
        and the median line; if the name can't be resolved, treated as a
        single fixed color for all bands, and `None` uses plain grey.
    quantiles_below_median : list of float, default [0.01, 0.05, 0.25]
        Quantiles below 0.5 defining the band edges; each is mirrored to
        ``1 - q`` to form one band, giving nested bands from widest to narrowest.
    lines : dict, optional
        The null values as thin lines (default display). Keys: ``"plot"`` (default True),
        ``"label"`` (legend entry, default "Null values"; False for none), ``"color"``
        (default "0.4"), ``"alpha"`` (opacity of one value; default "auto" = 40 / number of
        null values, within 0.03-0.35), ``"linewidth"`` (points, default 0.6), ``"height"``
        (fraction of the category spacing, default 0.7), ``"n_bins"`` (default 1000),
        ``"kwargs"`` (to `matplotlib.collections.LineCollection`).
    bands : dict, optional
        Band styling/labeling (keys: ``"plot"`` (default False), ``"label"``,
        ``"label_prefix"``, ``"alpha"``, ``"edgewidth"``, ``"edgestyle"``, ``"edgealpha"``,
        ``"kwargs"``).
    median_line : dict, optional
        Median line styling (keys: ``"plot"`` (default False), ``"label"``, ``"alpha"``,
        ``"kwargs"``).
    violins : dict, optional
        Violin plot of the null distribution (keys: ``"plot"`` (default False), ``"label"``
        (legend entry; False for none), ``"kwargs"`` (to `seaborn.violinplot`, over the
        defaults: outlines only, quartiles inside, black)).
    labels : dict, optional
        Forwarded to `Plot.label()`; the continuous axis defaults to
        `continuous_var` unless overridden.
    limits : dict, optional
        Forwarded to `Plot.limit()`.
    legend : dict, optional
        Legend placement/formatting (keys: ``"plot"``, ``"loc"``,
        ``"bbox_to_anchor"``, ``"nice_labels"``, ``"kwargs"``).

    Returns
    -------
    seaborn.objects.Plot
        The finalized, already-rendered `Plot` object.
    """
    lines, bands, median_line, violins = _nullplot_opts(lines, bands, median_line, violins)
    legend = _merge_opts("legend", dict(
        plot=True,
        loc="center left",
        bbox_to_anchor=(1.03, 0.5),   # a small gap between plot and legend
        nice_labels=True,
        kwargs={}
    ), legend)
    labels = _merge_opts("labels", {}, labels, allowed=_PLOT_LABEL_KEYS)
    limits = _merge_opts("limits", {}, limits, allowed=_PLOT_LIMIT_KEYS)
    
    # orientation   
    if categorical_axis not in ["x", "y"]: 
        raise ValueError("categorical_axis must be 'x' or 'y'!") 
    continuous_axis = "y" if categorical_axis == "x" else "x"
    
    # correct label
    labels = {
        continuous_axis: continuous_var
     } | labels
    
    # data
    #data_long[categorical_var] = pd.Categorical([str(c) for c in data_long[categorical_var]])
    
    # percentiles
    quantiles_below_median = np.array(quantiles_below_median)
    quantiles = np.concatenate([quantiles_below_median, np.array([0.5]), 1 - quantiles_below_median])
    quantiles.sort()
    data_quant = pd.concat(
        [data_long.groupby(categorical_var).quantile(q).rename(columns={continuous_var: q}) \
         for q in quantiles], 
        axis=1
    ).reset_index()
        
    # color
    colors = _null_band_colors(color_which, len(quantiles_below_median))
    
    ## PLOT OBJECT
    plot = sno.Plot() # data=data_long, **xy
    
    ## AREAS
    for i_q, q in enumerate(quantiles[quantiles < 0.5]):
        
        if bands["plot"]:
            xy = {
                categorical_axis: categorical_var,
                f"{continuous_axis}min": q,
                f"{continuous_axis}max": 1 - q
            }
            plot = plot.add(
                sno.Band(color=colors[i_q], alpha=bands["alpha"], edgewidth=bands["edgewidth"],
                         edgestyle=bands["edgestyle"], edgealpha=bands["edgealpha"], 
                         artist_kws=bands["kwargs"]),
                data=data_quant,
                **xy,
                label=f"{bands['label_prefix']}{q*100:.0f}/{(1-q)*100:.0f}" if bands["label"] else None
            )
    
    # MEDIAN
    if median_line["plot"]:
        xy = {
            categorical_axis: categorical_var,
            continuous_axis: 0.5,
        }
        plot = plot.add(
            sno.Line(color=colors[-1], alpha=median_line["alpha"], ), #artist_kws=lines["kwargs"]
            data=data_quant,
            **xy,
            label=median_line['label'] if median_line["label"] else None
        )
        
    # VIOLINS
    if violins["plot"]:
        xy = {
            categorical_axis: categorical_var,
            continuous_axis: continuous_var,
        }
        sns.violinplot(data=data_long, **xy, ax=ax, legend=False, **violins["kwargs"])
    
    # FINALIZE
    plot = plot.limit(**limits).label(**labels).on(ax).plot()

    # NULL LINES (after the seaborn layers: the categorical axis then carries their units)
    null_lines = None
    if lines["plot"]:
        cats = list(category_order) if category_order else list(pd.unique(data_long[categorical_var]))
        null_lines = _draw_null_lines(ax, data_long, categorical_var, continuous_var,
                                      categorical_axis, cats, lines)
        for k, v in limits.items():
            getattr(ax, f"set_{k}lim")(v)
        for k, v in labels.items():
            if k in ("x", "y") and not getattr(ax, f"get_{k}label")():
                getattr(ax, f"set_{k}label")(v)

    ## LEGEND
    if legend["plot"]:
        move_legend_fig_to_ax(fig, ax, loc=legend["loc"], bbox_to_anchor=legend["bbox_to_anchor"],
                              **legend["kwargs"])
        entries = []
        if null_lines is not None and lines["label"]:
            entries.append((_NullLinesProxy(lines["color"], lines["linewidth"]), lines["label"],
                            {_NullLinesProxy: _NullLinesHandler()}))
        if violins["plot"] and violins["label"]:
            vk = violins["kwargs"]
            entries.append((mpl.patches.Patch(facecolor="none", edgecolor=vk.get("edgecolor", "k"),
                                              linewidth=vk.get("linewidth", 1)),
                            violins["label"], {}))
        for handle, label, handler in entries[::-1]:
            _prepend_legend_entry(ax, handle, label, handler, legend)
    elif fig.legends:
        fig.legends.pop()

    return plot


# HEATMAP ==========================================================================================
# Cells are polygons in data units (one PolyCollection), edges in points. Legend handles and the
# legend column are tied to the axes by lazy transforms, so they match the cells after resizing,
# constrained layout, aspect adjustment and savefig(dpi=...).

def _unit_circle(n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return 0.5 * np.c_[np.cos(t), np.sin(t)]


# unit shapes centred at 0 that fill a 1 x 1 cell at size 1
_HM_UNIT = {
    "square": 0.5 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float),
    "circle": _unit_circle(),
    "diamond": 0.5 * np.array([[0, -1], [1, 0], [0, 1], [-1, 0]], float),
}
# factors that give shapes of equal size the area of the square (equal visual weight)
_HM_AREA = {"square": 1.0, "circle": np.sqrt(4 / np.pi), "diamond": np.sqrt(2)}
_HM_SHAPE_ALIASES = {"s": "square", "o": "circle", "D": "diamond", "d": "diamond"}
_HM_ENCODINGS = ("auto", "tiers", "z", None)
_HM_SYMBOLS = ("☆", "★")   # uncorrected only / corrected, as print_significance
# a five-pointed star's own centre (circumcentre) lies below the centre of its ink box (one
# point up, two down): lift by this fraction of the font size (measured, DejaVu Sans) so the
# star sits on the centre of a round marker
_HM_STAR_LIFT = 0.055
_HM_SYMBOL_BG = "0.55"         # grey disc behind the white legend symbols
_HM_CELL_RANGE = (0.22, 0.4)   # cell="auto": inches per cell
_HM_LINE_FRAC = 0.05           # linewidth="auto": fraction of the cell width
_HM_HOLLOW_STROKE = 0.05       # extra outline of ☆, fraction of its font size


def _hm_shape(shape):
    s = _HM_SHAPE_ALIASES.get(shape, shape)
    if s not in _HM_UNIT:
        lgr.critical_raise(f"Unknown heatmap shape {shape!r}; use one of {list(_HM_UNIT)} "
                           f"(or 's', 'o', 'D').", ValueError)
    return s


def _hm_area_factors(area_equal, shapes_used):
    """Scale factor per shape: equal areas for equal sizes (if `area_equal`), normalized so the
    largest shape in use fills the cell at size 1 (no marker extends beyond its cell)."""
    if not area_equal:
        return {s: 1.0 for s in _HM_UNIT}
    top = max((_HM_AREA[s] for s in shapes_used), default=1.0)
    return {s: _HM_AREA[s] / top for s in _HM_UNIT}


def _hm_verts(x, y, size, shape, factor):
    unit = _HM_UNIT[shape] * factor
    return np.c_[x, y][:, None, :] + unit[None] * np.asarray(size, float)[:, None, None]


class _PixelsToPoints(mtransforms.Affine2DBase):
    """Lazy pixels -> points scaling (72 / fig.dpi) that follows dpi changes, e.g. during
    savefig(dpi=...). ``fig.dpi_scale_trans.inverted()`` is a frozen snapshot instead."""
    is_separable = True

    def __init__(self, fig):
        super().__init__()
        self._fig = fig
        self.set_children(fig.dpi_scale_trans)

    def get_matrix(self):
        s = 72.0 / self._fig.dpi
        return np.array([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]])


def _hm_cell_points(ax):
    """Current width of one cell (one x data unit) of `ax` in points."""
    t = ax.transData
    return abs(t.transform((1, 0))[0] - t.transform((0, 0))[0]) * 72 / ax.figure.dpi


def _hm_handle(ax, shape, size, facecolor="0.3", edgecolor="none", linewidth=0.0,
               factor=1.0, symbol=None, symbol_size=None):
    """Legend handle: a cell of `shape` and `size` (fraction of a cell) drawn in the data units
    of `ax`, inside a box that also follows the cell size; the box origin is its centre.
    `factor` scales the shape (from `_hm_area_factors`). With `symbol`, the box holds that
    text symbol (in points `symbol_size`, colour `facecolor`) on a grey disc instead."""
    from matplotlib.offsetbox import DrawingArea
    min_pt = mpl.rcParams["legend.fontsize"]
    min_pt = mpl.font_manager.FontProperties(size=min_pt).get_size_in_points()

    class _CellBox(DrawingArea):
        def __init__(self):
            super().__init__(1, 1, 0, 0, clip=False)

        def _size(self):
            if symbol is not None:     # symbol entries: sized by the font, not the cell
                return max(symbol_size * 1.7, min_pt)
            return max(_hm_cell_points(ax), min_pt)

        width = property(lambda self: self._size(), lambda self, v: None)
        height = property(lambda self: self._size(), lambda self, v: None)
        xdescent = property(lambda self: self._size() / 2, lambda self, v: None)
        ydescent = property(lambda self: self._size() / 2, lambda self, v: None)

    box = _CellBox()
    if symbol is not None:     # white symbol on a grey disc, as on a cell marker
        box.add_artist(mpl.patches.Circle((0, 0), symbol_size * 0.78, facecolor=_HM_SYMBOL_BG,
                                          edgecolor="none", transform=box.get_transform()))
        box.add_artist(mpl.text.Text(
            0, _HM_STAR_LIFT * symbol_size, symbol, ha="center", va="center_baseline",
            fontsize=symbol_size, color=facecolor, transform=box.get_transform(),
            path_effects=(_hm_hollow_effect(symbol_size, facecolor)
                          if symbol == _HM_SYMBOLS[0] else None)))
        return box
    shape = _hm_shape(shape)
    unit = _HM_UNIT[shape] * factor * size
    trans = (mtransforms.AffineDeltaTransform(ax.transData) + _PixelsToPoints(ax.figure)
             + box.get_transform())
    box.add_artist(mpl.patches.Polygon(unit, closed=True, transform=trans, facecolor=facecolor,
                                       edgecolor=edgecolor, linewidth=linewidth))
    return box


def _hm_symbol_size(ax, fontsize):
    """Default ☆/★ size in points: 55 % of the cell, between 0.6x and 1.7x the font size
    (and never more than 62 % of the cell)."""
    cell = _hm_cell_points(ax)
    return float(min(np.clip(cell * 0.55, fontsize * 0.6, fontsize * 1.7), cell * 0.62))


def _hm_hollow_effect(size, color):
    """Path effect that thickens the thin outline of ☆ (a stroke in its own colour)."""
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=size * _HM_HOLLOW_STROKE, foreground=color)]


def _hm_groups(groups, n, name):
    """Runs of equal consecutive labels: [(label, first index, last index), ...]."""
    groups = list(groups)
    if len(groups) != n:
        lgr.critical_raise(f"{name} must have one label per {name.split('_')[0]} "
                           f"({n}), got {len(groups)}.", ValueError)
    runs, start = [], 0
    for i in range(1, n + 1):
        if i == n or groups[i] != groups[start]:
            runs.append((groups[start], start, i - 1))
            start = i
    return runs


def _hm_draw_groups(ax, runs, axis, line_kws, label_kws):
    """Separator lines between groups plus a group label outside the tick labels (placed at
    draw time from the tick-label extent, so long labels never overlap it)."""
    for _, _, last in runs[:-1]:
        if axis == "x":
            ax.axvline(last + 0.5, zorder=4, **line_kws)
        else:
            ax.axhline(last + 0.5, zorder=4, **line_kws)

    def _tick_bbox(renderer, which=axis):
        a = ax.xaxis if which == "x" else ax.yaxis
        bb = a.get_tightbbox(renderer)
        return bb if bb is not None else ax.get_window_extent(renderer)

    for label, first, last in runs:
        centre = (first + last) / 2
        rot = label_kws.get("rotation", 0) % 180
        if axis == "x":
            ax.annotate(str(label), xy=(centre, 0), xycoords=("data", _tick_bbox),
                        xytext=(0, -3), textcoords="offset points",
                        ha="center" if rot in (0, 90) else "right",
                        va="top", rotation_mode="anchor" if rot not in (0, 90) else "default",
                        annotation_clip=False, **label_kws)
        else:
            ax.annotate(str(label), xy=(0, centre), xycoords=(_tick_bbox, "data"),
                        xytext=(-4, 0), textcoords="offset points",
                        ha="right" if rot != 90 else "center", va="center",
                        annotation_clip=False, **label_kws)


HeatmapResult = namedtuple("HeatmapResult", ["fig", "ax", "collection", "cax", "legend"])


def heatmap(data=None, *,
            ax=None,
            sizes=None,
            tiers=None,
            mask=None,
            p=None,
            pc=None,
            z=None,
            encoding="auto",
            alpha=0.05,
            mc_method=None,
            highlight=None,
            symbols="auto",
            row_groups=None,
            col_groups=None,
            cmap="auto",
            vmin=None,
            vmax=None,
            center="auto",
            color="0.35",
            nan_color="0.85",
            background="0.95",
            shape="square",
            tier_map=None,
            area_equal=True,
            size_range=(0.3, 1.0),
            size_limits=None,
            size_scale="area",
            edgecolor="white",
            linewidth="auto",
            square=True,
            xticklabels="auto",
            yticklabels="auto",
            xlabel_rotation=45,
            colorbar=True,
            colorbar_label=None,
            cax=None,
            legend=True,
            size_label=None,
            size_legend_values=None,
            size_legend_fmt="{:.2g}",
            tier_label=None,
            highlight_label=None,
            cell="auto",
            figsize=None,
            fontsize=None,
            colorbar_kwargs=None,
            highlight_kwargs=None,
            symbol_kwargs=None,
            group_kwargs=None):
    """Heatmap of a 2D array whose cells can encode up to three further variables: size,
    significance tier (size and/or shape), and an outline.

    The typical use is a matrix of colocalizations (e.g. several Y maps x reference maps) with
    colour = colocalization, size = abs(Z) of each cell against its own null distribution
    (``encoding="z"``), and the significance as symbols, as in the categorical plot of
    :meth:`NiSpace.plot`: ☆ = uncorrected p < `alpha` only, ★ = corrected p < `alpha`.
    Without null-normalized values, ``encoding="tiers"`` shows the significance by the cell
    size instead (full cell = significant after correction, medium = uncorrected only, small =
    not significant). It also serves matrices without p-values, e.g. correlations between
    reference maps (with ``mask`` for one triangle).
    :meth:`NiSpace.plot` with ``kind="heatmap"`` calls this function.

    Cells, legend markers and the legend column are bound to the axes by transforms evaluated
    at draw time: legend markers always have the size of the cells, also after resizing, with
    constrained layout, or when saving at another dpi. Legends are placed to the right of the
    axes and are included in tight/constrained layouts.

    Parameters
    ----------
    data : 2D array-like or pandas.DataFrame, optional
        Values that set the cell colours. Without `data`, cells are drawn in `color`.
        Row/column labels are taken from the first DataFrame among the inputs.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into. If None, a figure is created with `cell` inches per cell.
    sizes : 2D array-like, optional
        Values that set the cell sizes, mapped from `size_limits` to `size_range`.
        Overrides the sizes of `encoding="z"`.
    tiers : 2D array-like, optional
        Categorical values, mapped to (shape, size factor) by `tier_map`. Overrides the tiers
        of `encoding="tiers"`. A tier mapped to None hides its cells.
    mask : 2D bool array-like, optional
        Cells where `mask` is True are not drawn (as in ``seaborn.heatmap``).
    p, pc : 2D array-like, optional
        Uncorrected and corrected p-values, used by `encoding`, `symbols` and
        ``highlight=True``.
    z : 2D array-like, optional
        Null-normalized colocalizations (e.g. from
        :meth:`NiSpace.get_normalized_colocalizations`), used by ``encoding="z"``.
    encoding : {"auto", "z", "tiers", None}, default "auto"
        ``"z"``: circles sized by ``abs(z)`` (`size_limits` default (0, 4), larger values
        drawn at full size); cells where `z` is NaN (no null distribution) get no marker.
        ``"tiers"``: square cells sized by significance: full size where ``pc < alpha``,
        medium where only ``p < alpha``, small otherwise (needs `p`; without `pc`, two tiers).
        ``"auto"``: ``"z"`` if `z` is given, else ``"tiers"`` if `p` is given, else None.
        None: only what `sizes`/`tiers`/`highlight` specify.
    alpha : float, default 0.05
        Significance level for `encoding`, `symbols` and the legend labels.
    mc_method : str, optional
        Correction method of `pc`, for the legend label (e.g. "fdr_bh").
    highlight : 2D bool array-like or bool, optional
        Cells to outline. True: cells with ``pc < alpha`` (or ``p < alpha``).
    symbols : "auto", bool or "corrected", default "auto"
        Significance symbols in the cells: ★ where ``pc < alpha``, ☆ where only
        ``p < alpha`` (without `pc`: ☆ where ``p < alpha``). ``"corrected"``: only ★.
        ``"auto"``: on with ``encoding="z"`` and p-values; with 30 or more rows or columns only
        ★ (☆ would be too small to tell apart). Drawn in white on the cell marker.
    row_groups, col_groups : array-like, optional
        One group label per row/column. Consecutive rows/columns with the same label form a
        group: a separator line is drawn between groups and the group label outside the tick
        labels (e.g. the sets of set-indexed reference maps).
    cmap : str or Colormap, default "auto"
        "auto": "RdBu_r" if the colour scale is centred (data on both sides of `center`),
        else "viridis".
    vmin, vmax : float, optional
        Colour limits. Default: symmetric around `center`, or the data range.
    center : float, "auto" or None, default "auto"
        Centre of a diverging colour scale. "auto": 0 if the data have both signs, else None
        (sequential scale).
    color : color, default "0.35"
        Cell colour without `data`.
    nan_color : color, default "0.85"
        Colour of cells whose `data` value is NaN.
    background : color or None, default "0.95"
        Full-size background square behind each cell (helps to read small cells). Only drawn
        when cells can be smaller than the cell (`sizes`, `tiers` or an `encoding`).
    shape : {"square", "circle", "diamond"}, default "square"
        Cell shape without `tiers` (``encoding="z"`` uses "circle").
    tier_map : dict, optional
        Tier value -> shape name or (shape name, size factor). Default for
        ``encoding="tiers"``: squares with factors 1, 0.62 and 0.3; otherwise the shapes
        square, circle, diamond in order of appearance.
    area_equal : bool, default True
        Give the shapes in use equal areas at equal sizes (circles and diamonds scaled to
        the area of the square). Either way, the largest shape fills the cell at size 1:
        no marker extends beyond its cell.
    size_range : (float, float), default (0.3, 1.0)
        Smallest and largest cell size, as fraction of the cell width.
    size_limits : (float, float), optional
        Values mapped to the ends of `size_range` (values outside are clipped). Default:
        (0, max) for nonnegative `sizes`, else (min, max).
    size_scale : {"area", "width"}, default "area"
        Map `sizes` linearly to the cell area (perceptually linear) or to its width.
    edgecolor : color, default "white"
        Edge colour of the cells.
    linewidth : float or "auto", default "auto"
        Width in points of the white lines between cells and around the markers. "auto":
        5 % of the cell width (0.8 pt for 0.22-inch cells, 1.4 pt for 0.4-inch cells), at
        least 0.5 pt. The outline of ☆ is thickened to match.
    square : bool, default True
        Square cells (equal aspect).
    xticklabels, yticklabels : "auto", list or False, default "auto"
        "auto": DataFrame columns/index, else integer positions. False hides them.
    xlabel_rotation : float, default 45
        Rotation of the column labels. Rotated labels end at their column (anchored at the end
        of the text, centred on the tick).
    colorbar : bool, default True
        Draw a colorbar (only with `data`).
    colorbar_label : str, optional
        Label beside the colorbar (rotated).
    cax : matplotlib.axes.Axes, optional
        Axes for the colorbar. Default: next to the heatmap, 0.15 inches wide, as tall as the
        heatmap within 1-1.5 inches. The legend goes below it, or into a second column to
        its right when the heatmap is shorter than colorbar and legend together.
    legend : bool, default True
        Draw the legend of sizes, tiers and outlines.
    size_label, tier_label, highlight_label : str, optional
        Legend titles/labels. Defaults depend on `encoding`.
    size_legend_values : list of float, optional
        Values shown in the size legend. Default: three values across `size_limits`.
    size_legend_fmt : str or callable, default "{:.2g}"
        Format of the size legend values (format string, or function value -> label).
        ``encoding="z"`` labels the top value "≥ 4" by default.
    cell : float or "auto", default "auto"
        Cell size in inches when the figure is created (no `ax`). "auto": 0.4 for up to 12
        rows/columns, smaller for larger matrices (``5 / max(rows, columns)``), at least 0.22
        (enough for the row labels).
    figsize : (float, float), optional
        Figure size when the figure is created; overrides `cell`.
    fontsize : float, optional
        Base font size of legend and symbols. Default: rcParams["font.size"].
    colorbar_kwargs : dict, optional
        Passed to ``fig.colorbar`` (e.g. ``ticks``, ``extend``, ``format``).
    highlight_kwargs : dict, optional
        ``edgecolor`` and ``linewidth`` (points) of the outlines (default "k", 1.0).
    symbol_kwargs : dict, optional
        ``fontsize`` and ``color`` of the significance symbols (default: fitted to the cell,
        white).
    group_kwargs : dict, optional
        ``color`` and ``linewidth`` of the separator lines (default "k", 0.8) and
        ``fontsize``, ``fontweight`` and ``rotation`` (default 0) of the group labels.

    Returns
    -------
    HeatmapResult
        Named tuple ``(fig, ax, collection, cax, legend)``: the cell PolyCollection, the
        colorbar axes (or None) and the legend offsetbox (or None).

    Examples
    --------
    >>> res = heatmap(colocs.T, p=p.T, pc=pc.T, mc_method="fdr_bh",
    ...               colorbar_label="Spearman's rho")                       # doctest: +SKIP
    >>> heatmap(corr, mask=np.triu(np.ones(corr.shape, bool)))               # doctest: +SKIP
    """
    from matplotlib.collections import PolyCollection
    from .utils.utils import _check_kwargs

    colorbar_kwargs = {} if colorbar_kwargs is None else dict(colorbar_kwargs)
    highlight_kwargs = _merge_opts("highlight_kwargs", {"edgecolor": "k", "linewidth": 1.0},
                                highlight_kwargs)
    group_kwargs = _merge_opts("group_kwargs", {"color": "k", "linewidth": 0.8, "fontsize": None,
                                          "fontweight": "normal", "rotation": 0}, group_kwargs)
    _check_kwargs(lgr, colorbar_kwargs, {"ticks", "extend", "format", "drawedges", "extendfrac",
                                      "extendrect", "spacing", "boundaries", "values"},
                  "heatmap() colorbar_kwargs")
    symbol_kwargs = {} if symbol_kwargs is None else dict(symbol_kwargs)
    _check_kwargs(lgr, symbol_kwargs, {"fontsize", "color"}, "heatmap() symbol_kwargs")
    if not (symbols in ("auto", "corrected") or isinstance(symbols, bool)):
        lgr.critical_raise(f"symbols must be 'auto', True, False or 'corrected', got "
                           f"{symbols!r}.", ValueError)
    if encoding not in _HM_ENCODINGS:
        lgr.critical_raise(f"encoding must be one of {_HM_ENCODINGS}, got {encoding!r}.",
                           ValueError)
    if size_scale not in ("area", "width"):
        lgr.critical_raise(f"size_scale must be 'area' or 'width', got {size_scale!r}.",
                           ValueError)

    # INPUTS -------------------------------------------------------------------------------------
    inputs = {"data": data, "sizes": sizes, "tiers": tiers, "mask": mask, "p": p, "pc": pc,
              "z": z,
              "highlight": None if isinstance(highlight, bool) else highlight}
    inputs = {k: v for k, v in inputs.items() if v is not None}
    if not inputs:
        lgr.critical_raise("heatmap() needs at least one 2D input (data, sizes, tiers, p, ...).",
                           ValueError)
    shapes_in = {k: np.shape(v) for k, v in inputs.items()}
    if any(len(s) != 2 for s in shapes_in.values()) or len(set(shapes_in.values())) != 1:
        lgr.critical_raise(f"All heatmap() inputs must be 2D with the same shape, got "
                           f"{shapes_in}.", ValueError)
    nr, nc = next(iter(shapes_in.values()))
    ref = next((v for v in inputs.values() if isinstance(v, pd.DataFrame)), None)

    def _ticklabels(given, axis):
        n = nc if axis == "x" else nr
        if given is False or given is None:
            return None
        if isinstance(given, str) and given == "auto":
            if ref is not None:
                idx = ref.columns if axis == "x" else ref.index
                return [str(l[0] if isinstance(l, tuple) and len(l) == 1 else l) for l in idx]
            return [str(i) for i in range(n)]
        given = [str(l) for l in given]
        if len(given) != n:
            lgr.critical_raise(f"{axis}ticklabels needs {n} labels, got {len(given)}.",
                               ValueError)
        return given
    xlabels, ylabels = _ticklabels(xticklabels, "x"), _ticklabels(yticklabels, "y")

    def _flat(arr, dtype=float):
        return np.asarray(arr, dtype=dtype).ravel()

    n = nr * nc
    yy, xx = np.mgrid[0:nr, 0:nc]
    xx, yy = xx.ravel().astype(float), yy.ravel().astype(float)
    keep = np.ones(n, bool) if mask is None else ~_flat(mask, bool)
    p_flat = None if p is None else _flat(p)
    pc_flat = None if pc is None else _flat(pc)
    sig_flat = pc_flat if pc_flat is not None else p_flat
    fontsize = fontsize or mpl.font_manager.FontProperties(
        size=mpl.rcParams["font.size"]).get_size_in_points()
    sig_name = _p_label(mc_method) if pc_flat is not None else r"$p$"

    # ENCODING PRESETS ---------------------------------------------------------------------------
    if encoding == "auto":
        encoding = "z" if z is not None else ("tiers" if p is not None else None)
    no_marker = np.zeros(n, bool)   # cells drawn as background only (no null distribution)
    if encoding == "tiers" and tiers is None:
        if p_flat is None:
            lgr.critical_raise("encoding='tiers' needs p (and optionally pc).", ValueError)
        lab_c = f"{_p_label(mc_method)} < {alpha:g}"
        lab_u = f"$p$ < {alpha:g}" + (" (uncorr.)" if pc_flat is not None else "")
        lab_n = "n.s."
        t = np.full(n, lab_n, object)
        t[p_flat < alpha] = lab_u
        if pc_flat is not None:
            t[pc_flat < alpha] = lab_c
        tiers = t.reshape(nr, nc)
        if tier_map is None:
            tier_map = ({lab_c: ("square", 1.0)} if pc_flat is not None else {}) | \
                       {lab_u: ("square", 1.0 if pc_flat is None else 0.62),
                        lab_n: ("square", 0.3)}
        tier_label = "Significance" if tier_label is None else tier_label
    elif encoding == "z":
        if sizes is None:
            if z is None:
                lgr.critical_raise("encoding='z' needs z (null-normalized colocalizations).",
                                   ValueError)
            sizes = np.abs(np.asarray(z, float))
            no_marker = ~np.isfinite(_flat(sizes))
            size_limits = (0, 4) if size_limits is None else size_limits
            size_label = r"$|Z|$ vs. null" if size_label is None else size_label
            size_legend_values = [1, 2, 3, 4] if size_legend_values is None \
                else size_legend_values
            size_legend_fmt = ((lambda v, top=size_limits[1]: f"≥ {v:.0f}" if v >= top
                                else f"{v:.0f}") if size_legend_fmt == "{:.2g}"
                               else size_legend_fmt)
            size_range = (0.12, 1.0) if size_range == (0.3, 1.0) else size_range
        shape = "circle" if shape == "square" else shape
    if symbols == "auto":
        symbols = encoding == "z" and sig_flat is not None
        if symbols and max(nr, nc) >= 30:
            symbols = "corrected"
            lgr.info(f"heatmap(): {nr} x {nc} cells - only ★ (corrected p < {alpha:g}) is "
                     "drawn; pass symbols=True for ☆ as well.")
    if symbols and sig_flat is None:
        lgr.critical_raise("symbols needs p (and optionally pc).", ValueError)
    if highlight is True:
        if sig_flat is None:
            lgr.critical_raise("highlight=True needs p or pc.", ValueError)
        highlight = (sig_flat < alpha).reshape(nr, nc)
        if highlight_label is None:
            highlight_label = f"{sig_name} < {alpha:g}"
    elif highlight is False:
        highlight = None

    # FIGURE -------------------------------------------------------------------------------------
    if isinstance(cell, str) and cell == "auto":
        cell = float(np.clip(5 / max(nr, nc), _HM_CELL_RANGE[0], _HM_CELL_RANGE[1]))
    if ax is None:
        if figsize is None:
            left, bottom, right, top = 2.5, 1.8, 1.8, 0.4
            figsize = (left + nc * cell + right, bottom + nr * cell + top)
            fig = plt.figure(figsize=figsize)
            ax = fig.add_axes((left / figsize[0], bottom / figsize[1],
                               nc * cell / figsize[0], nr * cell / figsize[1]))
        else:
            fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    fig = ax.figure

    # COLOURS ------------------------------------------------------------------------------------
    norm = cmap_obj = None
    if data is not None:
        cvals = _flat(data)
        finite = cvals[np.isfinite(cvals) & keep]
        if center == "auto":
            center = 0 if (finite.size and finite.min() < 0 < finite.max()) else None
        if center is not None:
            lim = np.nanmax(np.abs(finite - center)) if finite.size else 1.0
            lim = lim if lim > 0 else 1.0
            vmin = center - lim if vmin is None else vmin
            vmax = center + lim if vmax is None else vmax
            cmap = "RdBu_r" if cmap == "auto" else cmap
        else:
            vmin = (finite.min() if finite.size else 0) if vmin is None else vmin
            vmax = (finite.max() if finite.size else 1) if vmax is None else vmax
            cmap = "viridis" if cmap == "auto" else cmap
        cmap_obj = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
        norm = mpl.colors.Normalize(vmin, vmax)
        facecolors = cmap_obj(norm(cvals))
        facecolors[~np.isfinite(cvals)] = mpl.colors.to_rgba(nan_color)
    else:
        cvals = None
        facecolors = np.tile(mpl.colors.to_rgba(color), (n, 1))

    # SIZES --------------------------------------------------------------------------------------
    def _value_to_size(v):
        f = np.clip((np.asarray(v, float) - size_limits[0])
                    / ((size_limits[1] - size_limits[0]) or 1.0), 0, 1)
        if size_scale == "area":
            a0, a1 = size_range[0] ** 2, size_range[1] ** 2
            return np.sqrt(a0 + f * (a1 - a0))
        return size_range[0] + f * (size_range[1] - size_range[0])

    if sizes is not None:
        svals = _flat(sizes)
        finite = svals[np.isfinite(svals) & keep]
        if size_limits is None:
            lo = 0.0 if (finite.size == 0 or finite.min() >= 0) else finite.min()
            size_limits = (lo, finite.max() if finite.size else 1.0)
        cell_size = _value_to_size(svals)
        cell_size[~np.isfinite(svals)] = size_range[0]
    else:
        cell_size = np.full(n, 1.0)

    # SHAPES / TIERS -----------------------------------------------------------------------------
    if tiers is not None:
        tvals = np.asarray(tiers, object).ravel()
        if tier_map is None:
            uniq = [u for u in pd.unique(tvals) if not pd.isnull(u)]
            if len(uniq) > len(_HM_UNIT):
                lgr.critical_raise(f"tiers has {len(uniq)} values; pass a tier_map for more "
                                   f"than {len(_HM_UNIT)}.", ValueError)
            tier_map = dict(zip(uniq, _HM_UNIT))
        missing = [u for u in pd.unique(tvals) if not pd.isnull(u) and u not in tier_map]
        if missing:
            lgr.critical_raise(f"tier_map has no entry for tier value(s) {missing}.", KeyError)
        tier_map = {k: (v if isinstance(v, tuple) else (v, 1.0)) for k, v in tier_map.items()}
        cell_shape = np.empty(n, object)
        for i, v in enumerate(tvals):
            shp, fac = (None, 1.0) if pd.isnull(v) else tier_map[v]
            cell_shape[i] = _hm_shape(shp) if shp else None
            cell_size[i] *= fac
    else:
        cell_shape = np.full(n, _hm_shape(shape), object)
    shown = keep & np.array([s is not None for s in cell_shape])   # not masked / hidden tier
    afac = _hm_area_factors(area_equal, {s for s in cell_shape[shown] if s is not None}
                            or {_hm_shape(shape)})
    draw = shown & ~no_marker                                       # cells with a marker
    small_cells = sizes is not None or tiers is not None

    # DRAW ---------------------------------------------------------------------------------------
    lw0 = 0.6 if isinstance(linewidth, str) else linewidth     # "auto": set below
    bg_collection = None
    if background and small_cells:
        bg_collection = PolyCollection(
            _hm_verts(xx[keep], yy[keep], np.ones(keep.sum()), "square", 1.0),
            facecolors=background, edgecolors=edgecolor, linewidths=lw0, zorder=0)
        ax.add_collection(bg_collection)
    verts, fcs = [], []
    for shp in _HM_UNIT:
        sel = draw & (cell_shape == shp)
        if sel.any():
            verts.extend(_hm_verts(xx[sel], yy[sel], cell_size[sel], shp, afac[shp]))
            fcs.append(facecolors[sel])
    collection = PolyCollection(verts, facecolors=np.concatenate(fcs) if fcs else "none",
                                edgecolors=edgecolor, linewidths=lw0, zorder=1)
    ax.add_collection(collection)

    if highlight is not None:
        hsel = draw & _flat(highlight, bool)
        hverts = []
        for shp in _HM_UNIT:
            sel = hsel & (cell_shape == shp)
            if sel.any():
                hverts.extend(_hm_verts(xx[sel], yy[sel], cell_size[sel], shp, afac[shp]))
        ax.add_collection(PolyCollection(hverts, facecolors="none", zorder=2,
                                         edgecolors=highlight_kwargs["edgecolor"],
                                         linewidths=highlight_kwargs["linewidth"]))

    # AXES ---------------------------------------------------------------------------------------
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr - 0.5, -0.5)
    if square:
        ax.set_aspect("equal")
    if xlabels is None:
        ax.set_xticks([])
    else:
        # rotated labels end at their tick (anchored at the text end, centred on the tick)
        rot = xlabel_rotation % 180
        ax.set_xticks(np.arange(nc), xlabels, rotation=xlabel_rotation,
                      ha="center" if rot == 0 else "right",
                      va="top" if rot == 0 else "center",
                      rotation_mode="default" if rot == 0 else "anchor")
    if ylabels is None:
        ax.set_yticks([])
    else:
        ax.set_yticks(np.arange(nr), ylabels)
    ax.tick_params(length=0, pad=2)
    _layout.style_axes(ax, fontsize)
    if xlabels is not None and xlabel_rotation % 180:
        ax.tick_params(axis="x", pad=5)     # rotated labels: a little more room to the panel
    for spine in ax.spines.values():
        spine.set_visible(False)
    if isinstance(linewidth, str):
        if linewidth != "auto":
            lgr.critical_raise(f"linewidth must be a number or 'auto', got {linewidth!r}.",
                               ValueError)
        linewidth = max(_hm_cell_points(ax) * _HM_LINE_FRAC, 0.5)
        for c in (bg_collection, collection):
            if c is not None:
                c.set_linewidth(linewidth)
    # significance symbols: ★ corrected, ☆ uncorrected only (as print_significance)
    sym = np.full(n, "", object)
    if symbols:
        has_pc = pc_flat is not None
        if has_pc:
            sym[pc_flat < alpha] = _HM_SYMBOLS[1]
        if symbols != "corrected":
            sym[(p_flat < alpha) & (sym == "")] = _HM_SYMBOLS[0]
        sym[~shown] = ""

    # symbols in the cell centre: white (on the marker colour; the legend shows them on grey)
    if symbols:
        skw = {"fontsize": _hm_symbol_size(ax, fontsize), "color": "w"} \
            | symbol_kwargs
        hollow = _hm_hollow_effect(skw["fontsize"], skw["color"])
        for i in np.flatnonzero(sym != ""):
            ax.annotate(sym[i], (xx[i], yy[i]), xytext=(0, _HM_STAR_LIFT * skw["fontsize"]),
                        textcoords="offset points", zorder=3, ha="center",
                        va="center_baseline", annotation_clip=False,
                        path_effects=hollow if sym[i] == _HM_SYMBOLS[0] else None, **skw)

    gline = {"color": group_kwargs["color"], "linewidth": group_kwargs["linewidth"]}
    glabel = {"fontsize": group_kwargs["fontsize"] or fontsize,
              "fontweight": group_kwargs["fontweight"], "rotation": group_kwargs["rotation"]}
    if col_groups is not None:
        _hm_draw_groups(ax, _hm_groups(col_groups, nc, "col_groups"), "x", gline, glabel)
    if row_groups is not None:
        _hm_draw_groups(ax, _hm_groups(row_groups, nr, "row_groups"), "y", gline, glabel)

    # LEGENDS ------------------------------------------------------------------------------------
    # shared layout (core.plot_layout): colorbar right of the heatmap, the legend below it, or a
    # second column when it would reach below the column labels
    sections = []
    if legend and tiers is not None:
        rows = [(_hm_handle(ax, shp, fac, factor=afac[shp]), str(v))
                for v, (shp, fac) in tier_map.items() if shp]
        sections.append((tier_label or "", rows, False))
    if legend and sizes is not None:
        vals = size_legend_values
        if vals is None:
            vals = np.linspace(*size_limits, 4)[1:]
        hshape = _hm_shape(shape) if tiers is None else "circle"
        rows = [(_hm_handle(ax, hshape, float(_value_to_size(v)), factor=afac[hshape]),
                 size_legend_fmt(v) if callable(size_legend_fmt) else size_legend_fmt.format(v))
                for v in vals]
        sections.append((size_label or "", rows, True))
    if legend and symbols:
        # legend: at most 1.2x the font size (the rows follow the text, not the cells)
        ssize = min(symbol_kwargs.get("fontsize", _hm_symbol_size(ax, fontsize)), fontsize * 1.2)
        srows = _layout.significance_rows(pc_flat is not None, symbols != "corrected",
                                          pc_flat is not None, mc_method, alpha)
        sections.append(("Significance", [
            (_hm_handle(ax, "circle", 1.0, facecolor=symbol_kwargs.get("color", "w"),
                        symbol=s, symbol_size=ssize), lab)
            for s, lab in srows], False))
    if legend and highlight is not None and highlight_label:
        hshape = _hm_shape(shape) if tiers is None else "square"
        sections.append(("", [(_hm_handle(ax, hshape, 1.0, facecolor=background or "0.85",
                                          edgecolor=highlight_kwargs["edgecolor"],
                                          linewidth=highlight_kwargs["linewidth"],
                                          factor=afac[hshape]), highlight_label)], False))
    show_cbar = colorbar and cvals is not None
    cax, leg = _layout.side_legend(
        ax, sections, fontsize, cmap=cmap_obj if show_cbar else None, norm=norm,
        colorbar_label=colorbar_label, colorbar_kwargs=colorbar_kwargs, cax=cax,
        label_band=xlabels is not None)

    return HeatmapResult(fig, ax, collection, cax, leg)


def view_surf(data=None, parcellation=None, hemi="L", template="fsaverage", replace_nan=0,
              template_kwargs=None, parcellation_kwargs=None,
              verbose=False, **kwargs):
    """Quick interactive nilearn surface viewer for parcellated or vertex-wise
    data on a fetched `template`/`parcellation`.

    If `data` is a 1D array/Series matching the number of parcels, it is
    expanded to a vertex-wise surface map first; if it already matches the
    template's vertex count, it is used as-is. If `data` is omitted, the
    parcellation's own parcel indices are plotted. Thin wrapper around
    `nilearn.plotting.view_surf`; `**kwargs` are forwarded to it.

    Parameters
    ----------
    data : array-like, optional
        One value per parcel of `hemi` (requires `parcellation`) or per template vertex.
    parcellation : str, optional
        Name of a library parcellation with a surface version in `template`'s space.
    hemi : {"L", "R"}, default "L"
        Hemisphere to show.
    template : str, default "fsaverage"
        Surface template space (``"fsaverage"`` or ``"fsLR"``).
    replace_nan : float or False, default 0
        Value for NaN data and, with a parcellation, for the medial wall; ``False`` keeps NaN.
    template_kwargs, parcellation_kwargs : dict, optional
        Passed to :func:`~nispace.datasets.fetch_template` /
        :func:`~nispace.datasets.fetch_parcellation`.
    verbose : bool, default False
        Print progress messages.
    **kwargs
        Passed to ``nilearn.plotting.view_surf`` (default ``cmap="RdBu_r"``).

    Returns
    -------
    nilearn.plotting.html_surface.SurfaceView
    """
    set_log(lgr, verbose)
    
    # kwargs 
    template_kwargs = {} if template_kwargs is None else dict(template_kwargs)
    parcellation_kwargs = {} if parcellation_kwargs is None else dict(parcellation_kwargs)
    
    # parcellation and data
    if data is None and parcellation is None:
        raise ValueError("Either data or parcellation must be provided")
    
    # template
    if not isinstance(template, str):
        raise NotImplementedError(f"For now, template must be a string: {list(template_lib.keys())}")
    else:
        space = template
        template = fetch_template(template, hemi=hemi, **template_kwargs, verbose=verbose)
        template = images.load_gifti(template)
        template_arr = template.agg_data()  # (coordinates, faces)
        n_vertices = template_arr[0].shape[0]
        
    # parcellation
    if parcellation is not None:
        if not isinstance(parcellation, str):
            raise NotImplementedError(f"For now, parcellation must be a string: {list(parcellation_lib.keys())}")
        else:
            parc_obj = fetch_parcellation(parcellation, space=space,
                                          **{"verbose": verbose} | parcellation_kwargs)
            parc = parc_obj.get_image()
            labels = list(parc_obj.get_labels())
            parc_arr = parc[0 if hemi == "L" else 1].agg_data()
            labels = [l for l in labels if f"hemi-{hemi}" in l]
    if data is None:
        data = np.trim_zeros(np.unique(parc_arr))
        
    # data
    if not isinstance(data, (list, pd.Series, pd.DataFrame, np.ndarray)):
        raise ValueError(f"Data must be a list, pd.Series, pd.DataFrame or np.array, not {type(data)}")
    else:
        data = np.squeeze(np.array(data))
    if data.ndim > 1:
        raise ValueError(f"Data must be a 1D array, not {data.ndim}D")
    
    # check dimensions
    if len(data) == n_vertices:
        data_arr = data.astype(float)
    elif parcellation is not None:
        if len(data) == len(labels):
            data_arr = vect_to_vol_arr(data.astype(float), parc_arr,
                                       np.trim_zeros(np.unique(parc_arr)), np.nan)
        else:
            raise ValueError(f"Data length ({len(data)}) must match the number of parcels "
                             f"({len(labels)}) or of template vertices ({n_vertices}).")
    else:
        raise ValueError(f"Data length ({len(data)}) must match the number of template "
                         f"vertices ({n_vertices}), or pass a parcellation.")
    # replace nan
    if replace_nan is not False:
        data_arr = np.nan_to_num(data_arr, nan=replace_nan)
    
    # plot
    return view_surf_nilearn(surf_map=data_arr, surf_mesh=template_arr, **{"cmap": "RdBu_r"} | kwargs)


# ==============================================================================================
# BRAIN PLOT
# ==============================================================================================

def _auto_vmin_vmax(data_flat, symmetric, vmin=None, vmax=None):
    """Compute display range from a flat data array, optionally centering at 0."""
    data_flat = data_flat[np.isfinite(data_flat)]
    if data_flat.size == 0:
        # all-NaN map (drawn blank): any range will do
        data_flat = np.array([-1.0, 1.0]) if symmetric else np.array([0.0, 1.0])
    v_min = float(vmin) if vmin is not None else float(np.nanmin(data_flat))
    v_max = float(vmax) if vmax is not None else float(np.nanmax(data_flat))
    if symmetric:
        lim = max(abs(v_min), abs(v_max))
        return -lim, lim
    return v_min, v_max


_LEVEL_ALIASES = {
    "cortex": "cx",   "cx": "cx",
    "subcortex": "sc", "sc": "sc",
    "wholebrain": "cx+sc", "combined": "cx+sc",
    "cortex+subcortex": "cx+sc", "cx+sc": "cx+sc",
    "cx+sc": "cx+sc",
}


def _parse_level(level):
    """Normalise *level* to None, "cx", "sc", or ("cx", "sc")."""
    if level is None:
        return None
    if isinstance(level, (tuple, list)):
        parts = [_LEVEL_ALIASES.get(str(p).lower(), str(p)) for p in level]
        if parts == ["cx", "sc"]:
            return ("cx", "sc")
        raise ValueError(f"level tuple {level!r} must be ('cx','sc') or equivalent.")
    canon = _LEVEL_ALIASES.get(str(level).lower())
    if canon is None:
        raise ValueError(
            f"level={level!r} not recognised. "
            f"Choose from: {sorted(set(_LEVEL_ALIASES.keys()))}."
        )
    return ("cx", "sc") if canon == "cx+sc" else canon


def _parse_tuple_param(value, param_name):
    """Parse a '+'-separated string or 2-tuple into a (a, b) tuple.

    A plain string (no '+') is returned as-is.
    """
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        if len(value) == 2:
            return tuple(value)
        raise ValueError(f"{param_name} tuple must have exactly 2 elements.")
    if isinstance(value, str) and "+" in value:
        parts = value.split("+", 1)
        if len(parts) != 2:
            raise ValueError(f"{param_name}='{value}' must contain exactly one '+'.")
        return tuple(parts)
    return value  # plain string — return unchanged


def _load_fslr_assets(surf_mesh="inflated", res="32k"):
    """Load fsLR surface geometry, sulcal background, and medial wall mask.

    Parameters
    ----------
    surf_mesh : str
        Surface geometry descriptor.
    res : str
        Resolution, one of "4k", "8k", "32k", "164k".

    Returns
    -------
    surf_geom : (lh_GiftiImage, rh_GiftiImage)
    bg_data   : (sulc_lh_array, sulc_rh_array)
    medial    : (medial_lh_array, medial_rh_array)
    """
    from .datasets import fetch_template
    _valid_mesh = {"midthickness", "inflated", "sphere"}
    if res in ("32k", "164k"):
        _valid_mesh.add("veryinflated")
    if surf_mesh not in _valid_mesh:
        lgr.warning(
            f"surf_mesh='{surf_mesh}' not available for fsLR/{res}. "
            f"Choose from: {sorted(_valid_mesh)}. Falling back to 'inflated'."
        )
        surf_mesh = "inflated"
    surf_lh, surf_rh = fetch_template("fsLR", res=res, desc=surf_mesh, verbose=False)
    sulc_lh_path, sulc_rh_path = fetch_template("fsLR", res=res, desc="sulc", verbose=False)
    medial_lh_path, medial_rh_path = fetch_template("fsLR", res=res, desc="medial", verbose=False)
    surf_lh = images.load_gifti(str(surf_lh))
    surf_rh = images.load_gifti(str(surf_rh))
    sulc_lh = -images.load_gifti(str(sulc_lh_path)).agg_data()
    sulc_rh = -images.load_gifti(str(sulc_rh_path)).agg_data()
    medial_lh = images.load_gifti(str(medial_lh_path)).agg_data()
    medial_rh = images.load_gifti(str(medial_rh_path)).agg_data()
    return (surf_lh, surf_rh), (sulc_lh, sulc_rh), (medial_lh, medial_rh)


def _load_fsaverage_assets(surf_mesh="pial", res="41k"):
    """Load fsaverage surface geometry, sulcal background, and medial wall mask.

    Parameters
    ----------
    surf_mesh : str
        Surface geometry descriptor.
    res : str
        Resolution, one of "3k", "10k", "41k", "164k".

    Returns
    -------
    surf_geom : (lh_GiftiImage, rh_GiftiImage)
    bg_data   : (sulc_lh_array, sulc_rh_array)
    medial    : (medial_lh_array, medial_rh_array)
    """
    from .datasets import fetch_template
    valid = {"pial", "white", "inflated", "sphere"}
    if surf_mesh not in valid:
        lgr.warning(
            f"surf_mesh='{surf_mesh}' not available for fsaverage/{res}. "
            f"Choose from: {sorted(valid)}. Falling back to 'pial'."
        )
        surf_mesh = "pial"
    surf_lh, surf_rh = fetch_template("fsaverage", res=res, desc=surf_mesh, verbose=False)
    sulc_lh_path, sulc_rh_path = fetch_template("fsaverage", res=res, desc="sulc", verbose=False)
    medial_lh_path, medial_rh_path = fetch_template("fsaverage", res=res, desc="medial", verbose=False)
    surf_lh = images.load_gifti(str(surf_lh))
    surf_rh = images.load_gifti(str(surf_rh))
    sulc_lh = -images.load_gifti(str(sulc_lh_path)).agg_data()
    sulc_rh = -images.load_gifti(str(sulc_rh_path)).agg_data()
    medial_lh = images.load_gifti(str(medial_lh_path)).agg_data()
    medial_rh = images.load_gifti(str(medial_rh_path)).agg_data()
    return (surf_lh, surf_rh), (sulc_lh, sulc_rh), (medial_lh, medial_rh)


def _data_to_surf_verts(data_lh, data_rh, parc_arr_lh, parc_arr_rh, medial=None):
    """Map per-parcel 1-D data to per-vertex arrays for both hemispheres.

    Medial wall vertices are set to NaN when a medial wall mask is provided
    (fslr32k: medial[h]==0 marks the medial wall).
    """
    idc_lh = np.trim_zeros(np.unique(parc_arr_lh)).astype(np.float64)
    idc_rh = np.trim_zeros(np.unique(parc_arr_rh)).astype(np.float64)
    vert_lh = vect_to_vol_arr(
        data_lh.astype(np.float64), parc_arr_lh.astype(np.float64), idc_lh
    )
    vert_rh = vect_to_vol_arr(
        data_rh.astype(np.float64), parc_arr_rh.astype(np.float64), idc_rh
    )
    if medial is not None:
        vert_lh = np.where(medial[0] == 0, np.nan, vert_lh)
        vert_rh = np.where(medial[1] == 0, np.nan, vert_rh)
    return vert_lh, vert_rh


def _drawn_top(fig, ax):
    """Top (figure fraction) of the content actually drawn inside ``ax`` and its child
    axes -- projected 3D surface meshes and images -- or None if nothing is measurable.
    Requires a prior ``fig.draw_without_rendering()`` (3D paths are only projected on draw).
    """
    to_fig = fig.transFigure.inverted()
    tops = []
    stack = [ax]
    while stack:
        a = stack.pop()
        stack.extend(a.child_axes)
        for c in a.collections:
            paths = [p.vertices for p in c.get_paths() if len(p.vertices)]
            if not paths:
                continue
            v = np.concatenate(paths)
            v = v[np.isfinite(v).all(axis=1)]
            if len(v):
                tops.append(to_fig.transform(a.transData.transform(v))[:, 1].max())
        for im in a.images:
            bb = im.get_window_extent()
            if np.isfinite(bb.y1):
                tops.append(to_fig.transform((0, bb.y1))[1])
    return max(tops) if tops else None


def _darken_surface_bg(bg, faces, darkness):
    """Rescale a surface background map (e.g. sulcal depth) so that nilearn's
    ``plot_surf`` shades it as nilearn < 0.13 did with ``darkness``.

    nilearn averages the background per face, min-max scales the face values to
    [0, 1] if they leave that range, and maps them with ``gray_r`` (0 = white,
    1 = black). nilearn < 0.13 then multiplied the scaled values by ``darkness``.
    Scaling the vertex values linearly with the face range and multiplying by
    ``darkness`` gives exactly these face values, which stay within [0, 1], so
    nilearn >= 0.13 leaves them unchanged.
    """
    if darkness is None or bg is None:
        return bg
    bg = np.asarray(bg, dtype=float)
    face_vals = bg[faces].mean(axis=1)
    fmin, fmax = np.nanmin(face_vals), np.nanmax(face_vals)
    if (fmin < 0 or fmax > 1) and fmax > fmin:
        bg = (bg - fmin) / (fmax - fmin)
        # rounding can leave a face mean at -1e-17 or 1 + 1e-16, and nilearn would
        # then rescale again, undoing darkness: remove these rounding errors
        face_vals = bg[faces].mean(axis=1)
        bg = bg - min(np.nanmin(face_vals), 0)
        bg = bg / max(np.nanmax(bg[faces].mean(axis=1)), 1)
    return bg * darkness


def _render_surf_row(ax, fig, vert_lh, vert_rh, parc_arr_lh, parc_arr_rh,
                     surf_geom, bg_data, views, cmap, vmin, vmax,
                     symmetric_cmap, bg_on_data, threshold, alpha,
                     plot_contours, zoom, black_bg=False, **kwargs):
    """Render one brain map onto surfaces inside *ax* via n inset 3-D subaxes."""
    surf_lh, surf_rh = surf_geom
    n_views = len(views)

    # Bake alpha into the colormap once before the per-view loop.
    # With bg_on_data=False the colormap alpha is preserved; mix_colormaps
    # then produces: stat_color*alpha + bg_color*(1-alpha) — the correct blend.
    # When alpha==1 we fall through to the normal bg_on_data behaviour.
    import matplotlib.colors as _mcolors
    _plot_cmap = cmap
    _plot_bg_on_data = bg_on_data
    if alpha is not None and float(alpha) != 1.0:
        _a = float(alpha)
        _cmap_obj = (mpl.colormaps[cmap] if isinstance(cmap, str)
                     else cmap if isinstance(cmap, _mcolors.Colormap)
                     else _mcolors.LinearSegmentedColormap.from_list("_c", cmap))
        _rgba = _cmap_obj(np.linspace(0, 1, 256))
        _rgba[:, 3] = _a
        _plot_cmap = _mcolors.ListedColormap(_rgba)
        _plot_bg_on_data = False  # let colormap alpha drive the blend

    for i, view_str in enumerate(views):
        hemi_str, view_name = view_str.split("_", 1)
        is_left = hemi_str == "left"
        surf      = surf_lh      if is_left else surf_rh
        bg        = bg_data[0]   if (bg_data is not None and is_left) else (
                    bg_data[1]   if bg_data is not None else None)
        vert      = vert_lh      if is_left else vert_rh
        parc_arr  = parc_arr_lh  if is_left else parc_arr_rh

        ax_3d = ax.inset_axes([i / n_views, 0, 1 / n_views, 1], projection="3d")

        plot_surf_stat_map(
            surf_mesh=surf.agg_data(),
            stat_map=vert,
            bg_map=bg,
            hemi=hemi_str,
            view=view_name,
            cmap=_plot_cmap,
            vmin=vmin,
            vmax=vmax,
            symmetric_cbar=symmetric_cmap,
            bg_on_data=_plot_bg_on_data,
            threshold=threshold,
            colorbar=False,
            axes=ax_3d,
            figure=fig,
            **kwargs,
        )
        if plot_contours:
            # levels/labels/colors must all have the same length; computing
            # levels explicitly avoids nilearn's default [1:]-skip which
            # drops label 1 when the gifti has no background (label 0).
            _levels = list(np.trim_zeros(np.unique(parc_arr)).astype(int))
            plot_surf_contours(
                surf_mesh=surf.agg_data(),
                roi_map=parc_arr,
                hemi=hemi_str,
                view=view_name,
                levels=_levels,
                labels=[None] * len(_levels),
                colors=["k"] * len(_levels),
                axes=ax_3d,
                figure=fig,
            )
        if black_bg:
            ax_3d.set_facecolor("black")
            for _pane in (ax_3d.xaxis.pane, ax_3d.yaxis.pane, ax_3d.zaxis.pane):
                _pane.fill = True
                _pane.set_facecolor("black")
                _pane.set_edgecolor("black")
        ax_3d.set_box_aspect(ax_3d.get_box_aspect(), zoom=zoom)


def _data_to_volume(data, ref_nii, labels_in_img, bg_value=np.nan):
    """Project per-parcel *data* onto a NIfTI volume using *labels_in_img* as the mapping.

    Voxels outside all parcels and NaN data entries are filled with *bg_value*
    (default NaN → nilearn converts these to 0 via nan_to_num).
    """
    parc_arr = ref_nii.get_fdata()
    stat_arr = np.full(parc_arr.shape, bg_value, dtype=np.float32)
    n = min(len(labels_in_img), len(data))
    if n == 0:
        return new_img_like(ref_nii, stat_arr, copy_header=True)
    labels = np.asarray(labels_in_img, dtype=np.float64)[:n]
    vals = np.asarray(data, dtype=np.float64)[:n]
    vals = np.where(np.isfinite(vals), vals, bg_value)
    # one lookup pass over the volume instead of one full-volume comparison per label
    order = np.argsort(labels, kind="stable")
    labels_sorted = labels[order]
    pos = np.clip(np.searchsorted(labels_sorted, parc_arr), 0, n - 1)
    hit = labels_sorted[pos] == parc_arr
    stat_arr[hit] = vals[order][pos[hit]]
    return new_img_like(ref_nii, stat_arr, copy_header=True)


def _glass_content_bbox(sub_ax):
    """Data-coordinate bbox (x0, x1, y0, y1) of the visible (unmasked) stat-map pixels drawn
    into one glass-brain view, or None."""
    boxes = []
    for im in sub_ax.get_images():
        arr = im.get_array()
        if arr is None:
            continue
        arr = np.ma.asarray(arr)
        if arr.ndim == 3:   # RGBA: visible where alpha > 0
            vis = (np.asarray(arr[..., 3]) > 0) if arr.shape[-1] == 4 else \
                ~np.ma.getmaskarray(arr).all(-1)
        else:
            vis = ~np.ma.getmaskarray(arr) & np.isfinite(np.ma.filled(arr, np.nan))
        if not vis.any():
            continue
        rows, cols = np.nonzero(vis)
        nr, nc = vis.shape
        l, r, b, t = im.get_extent()
        xs = l + (r - l) * np.array([cols.min(), cols.max() + 1]) / nc
        if im.origin == "upper":
            ys = t + (b - t) * np.array([rows.max() + 1, rows.min()]) / nr
        else:
            ys = b + (t - b) * np.array([rows.min(), rows.max() + 1]) / nr
        boxes.append((xs.min(), xs.max(), ys.min(), ys.max()))
    if not boxes:
        return None
    boxes = np.array(boxes)
    return boxes[:, 0].min(), boxes[:, 1].max(), boxes[:, 2].min(), boxes[:, 3].max()


def _fit_glass_views(view_axes, parent_ax, gap_frac=0.025, pad_frac=0.015):
    """Lay out glass-brain views on their drawn content at one common scale.

    nilearn gives every view a fixed-width axes (from the full-brain extent) via an axes locator;
    zooming those around their centres leaves small content (e.g. subcortex only) at different
    heights and with uneven gaps. Here the locator is removed and each view is cropped to its
    content and placed explicitly: one mm-to-inch scale for all views (a voxel has the same size
    everywhere), centred on one horizontal line, equal gaps, the block centred in `parent_ax`.
    Axis directions are kept (the left lateral view has an inverted x axis).
    """
    boxes = [_glass_content_bbox(a) for a in view_axes]
    if any(b is None for b in boxes):
        return
    fig = parent_ax.figure
    fw, fh = fig.get_size_inches()
    pp = parent_ax.get_position()
    W, H = pp.width * fw, pp.height * fh
    pad = pad_frac * max(max(x1 - x0, y1 - y0) for x0, x1, y0, y1 in boxes)
    ws = [x1 - x0 + 2 * pad for x0, x1, y0, y1 in boxes]
    hs = [y1 - y0 + 2 * pad for x0, x1, y0, y1 in boxes]
    gap = gap_frac * W
    scale = min((W - gap * (len(view_axes) - 1)) / sum(ws), H / max(hs))   # inches per mm
    x = pp.x0 * fw + (W - scale * sum(ws) - gap * (len(view_axes) - 1)) / 2
    yc = pp.y0 * fh + H / 2
    for a, (x0, x1, y0, y1), w, h in zip(view_axes, boxes, ws, hs):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        xl, yl = (cx - w / 2, cx + w / 2), (cy - h / 2, cy + h / 2)
        a.set_xlim(xl[::-1] if a.xaxis_inverted() else xl)
        a.set_ylim(yl[::-1] if a.yaxis_inverted() else yl)
        a.set_axes_locator(None)   # otherwise nilearn re-positions the axes at draw time
        a.set_position([x / fw, (yc - scale * h / 2) / fh, scale * w / fw, scale * h / fh])
        x += scale * w + gap


def _render_vol_row(ax, fig, stat_nii, bg_img, kind, display_mode, cut_coords,
                    cmap, vmin, vmax, symmetric_cmap, threshold, alpha,
                    draw_cross, colorbar, dim="auto", colorbar_label="", colorbar_inset=None,
                    draw_brain=True, zoom=1.0, black_bg=False, fit_views=False,
                    **kwargs):
    """Render one brain map as a glass brain or anatomical slices into *ax*."""
    if kind == "glass":
        _axes_before = set(id(a) for a in fig.axes)
        plot_glass_brain(
            stat_nii,
            figure=fig, axes=ax,
            display_mode=display_mode,
            transparency=alpha,  # controls stat map overlay opacity
            plot_abs=False,
            cmap=cmap, vmin=vmin, vmax=vmax,
            symmetric_cbar=symmetric_cmap,
            threshold=threshold,
            colorbar=False,
            annotate=False,
            black_bg=black_bg,
            **kwargs,
        )
        _new_axes = [a for a in fig.axes if id(a) not in _axes_before]
        if not draw_brain:
            for _sub_ax in _new_axes:
                for _patch in _sub_ax.patches:
                    _patch.set_visible(False)
        if zoom != 1.0:
            for _sub_ax in _new_axes:
                for _getter, _setter in (
                    (_sub_ax.get_xlim, _sub_ax.set_xlim),
                    (_sub_ax.get_ylim, _sub_ax.set_ylim),
                ):
                    _lo, _hi = _getter()
                    _center = (_lo + _hi) / 2
                    _half = (_hi - _lo) / (2 * zoom)
                    _setter(_center - _half, _center + _half)
        if fit_views and len(_new_axes) > 1:
            _fit_glass_views([a for a in _new_axes if a.get_images()], ax)
        if colorbar:
            _norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
            _sm = plt.cm.ScalarMappable(cmap=cmap, norm=_norm)
            _sm.set_array([])
            _inset = colorbar_inset if colorbar_inset is not None else [1.02, 0.15, 0.02, 0.7]
            _cax = ax.inset_axes(_inset)
            fig.colorbar(_sm, cax=_cax)
            if colorbar_label:
                _cax.set_title(colorbar_label, fontsize="medium")
    else:  # slice
        plot_stat_map(
            stat_nii,
            bg_img=bg_img,
            cut_coords=cut_coords,
            draw_cross=draw_cross,
            figure=fig, axes=ax,
            cmap=cmap, vmin=vmin, vmax=vmax,
            symmetric_cbar=symmetric_cmap,
            colorbar=False,
            threshold=threshold,
            display_mode=display_mode,
            black_bg=black_bg,
            annotate=False,
            transparency=alpha,
            dim=dim,
            **kwargs,
        )
        if colorbar:
            _norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
            _sm = plt.cm.ScalarMappable(cmap=cmap, norm=_norm)
            _sm.set_array([])
            _inset = colorbar_inset if colorbar_inset is not None else [1.04, 0.25, 0.02, 0.5]
            _cax = ax.inset_axes(_inset)
            fig.colorbar(_sm, cax=_cax)
            if colorbar_label:
                _cax.set_title(colorbar_label, fontsize="medium")


def brainplot(
    data,
    parcellation=None,
    level=None,
    kind=None,
    space=None,
    surf_mesh="inflated",
    views=None,
    plot_contours=False,
    zoom=None,
    bg_on_data=True,
    darkness=0.7,
    dim="auto",
    threshold="auto",
    alpha=0.8,
    display_mode=None,
    cut_coords=None,
    bg_img=None,
    draw_cross=False,
    draw_brain=True,
    black_bg=False,
    cmap=None,
    vmin=None,
    vmax=None,
    shared_colorscale=False,
    symmetric_cmap="auto",
    colorbar=True,
    colorbar_label="",
    colorbar_inset=None,
    ncols=1,
    title="auto",
    title_fontsize=None,
    hspace=None,
    wspace=None,
    figsize=None,
    fig=None,
    axes=None,
    title_kwargs=None,
    verbose=False,
    **kwargs,
):
    """Plot brain maps onto surfaces or anatomical volumes.

    Parameters
    ----------
    data : pd.DataFrame, pd.Series, array-like, NIfTI image, or GIfTI pair
        Tabular input: shape (n_maps, n_parcels) — requires *parcellation*.
        DataFrame columns (Series index) are matched to the parcels by label, in
        any order; arrays and default integer columns are read in parcellation order.
        NIfTI image (``nib.Nifti1Image`` or path): 3D volume for glass/slice
        plots — *parcellation* must be ``None``.
        GIfTI pair: ``(lh, rh)`` tuple or list of such tuples for surface
        plots, where each element is a ``nib.GiftiImage``, a path, or a
        vertex-data array — *parcellation* must be ``None``.
    parcellation : Parcellation, str, Path, NIfTI image, GIfTI image, tuple, or None
        Parcellation to use for mapping tabular data onto the brain.
        Required when *data* is tabular; must be ``None`` for NIfTI/GIfTI image input.
        Accepted forms:

        * ``Parcellation`` — a fitted NiSpace Parcellation object.
        * ``str`` — NiSpace library name (e.g. ``"Schaefer400"``) **or** a
          file-system path to a NIfTI/GIfTI parcellation image.
        * ``pathlib.Path`` — path to a NIfTI or GIfTI parcellation image.
        * ``nib.Nifti1Image`` — volumetric parcellation image.
        * ``nib.GiftiImage`` or ``tuple`` — surface parcellation; pass a
          ``(lh, rh)`` tuple where each element is a ``GiftiImage`` or path.
    level : {"cortex", "cx", "subcortex", "sc", "wholebrain", "combined", "cx+sc"} or tuple, optional
        Brain compartment to render. ``None`` (default) preserves existing
        behaviour. ``"cortex"``/``"cx"`` renders cortex only; ``"subcortex"``/
        ``"sc"`` renders subcortex only (auto: glass, ``draw_brain=False``,
        ``zoom=2.0``). ``"wholebrain"``/``"combined"``/``"cx+sc"``/``("cx","sc")``
        renders both in a stacked cx-over-sc layout (requires combined parcellation).
        For wholebrain mode, *kind* and *space* may be ``"cx_kind+sc_kind"``
        strings or 2-tuples to set per-level values independently.
    kind : {"surface", "glass", "slice", "combined"}, optional
        Rendering mode. Defaults to ``"surface"`` when *parcellation* is a
        GIfTI image/tuple or a surface-only Parcellation, and ``"glass"``
        otherwise. ``"combined"`` is an alias for ``level="wholebrain"`` with
        default kinds; pass ``"glass"`` or ``"slice"`` to render any parcellation
        as a plain MNI volume.
    space : str, optional
        Parcellation space to use for rendering. Defaults to fsLR for
        surface plots and MNI152NLin6Asym for volume plots. For GIfTI
        image input, the resolution is auto-detected from vertex count and
        ``space`` determines fsLR vs fsaverage (default: fsLR).
    surf_mesh : {"inflated", "pial", "midthickness", "veryinflated"}
        Surface geometry. For fsLR, available options depend on resolution
        (``veryinflated`` only at 32k/164k). Ignored for non-surface plots.
    views : list of str, optional
        Surface views as "<hemi>_<perspective>" strings.
        Default: ["left_lateral", "left_medial", "right_medial", "right_lateral"].
    plot_contours : bool
        Draw black parcel borders on surface plots.
    zoom : float, optional
        Zoom factor applied to each brain panel. Defaults to ``1.5`` for
        surface plots and ``1.0`` for glass/slice (no zoom).
    bg_on_data : bool
        Overlay sulcal shading on top of the statistical map.
    darkness : float or None, optional
        Darkness of the sulcal shading in surface plots, from 0 (white, no shading)
        to 1 (sulci black). Default 0.7, the look of nilearn < 0.13. ``None``
        uses nilearn's current default, which corresponds to 1. Has no effect on
        glass and slice plots (see ``dim`` for slice plots).
    dim : float or "auto"
        Dimming factor for the anatomical background in slice plots.
        Roughly −2 (more contrast) to +2 (dimmer). Default ``"auto"``.
    threshold : float, "auto", or None
        Values with absolute value below threshold are not displayed.
        Default ``"auto"`` sets threshold to ``min(|data|) / 2``, masking
        background zeros while keeping all parcel values visible. Pass
        ``None`` to disable thresholding entirely.
    alpha : float, optional
        Transparency of the statistical map. Default 0.8 for all kinds.
    display_mode : str, optional
        Nilearn display mode for glass/slice. Defaults to "lyrz" for glass
        (left, posterior, right, top) and "ortho" for slice.
    cut_coords : int or list, optional
        Number of auto-cuts or explicit coordinates for slice plots.
    bg_img : NIfTI image or path, optional
        Background anatomical for slice plots. Auto-fetched from NiSpace
        templates when None.
    draw_cross : bool
        Draw crosshair lines at slice positions.
    draw_brain : bool
        Draw the glass brain outline (grey wireframe). Set to ``False`` to
        show only the statistical overlay without the brain silhouette.
        Only applies to ``kind="glass"``.
    black_bg : bool
        Use a black figure and axes background. For glass/slice this is
        forwarded to nilearn's ``black_bg`` parameter; for surface it sets
        the figure patch and 3-D axes pane colors to black.
    cmap : str, optional
        Colormap name. Defaults to "RdBu_r" when the colorscale is symmetric
        and "viridis" otherwise (see symmetric_cmap).
    vmin, vmax : float, optional
        Color scale limits. None = auto-computed per map.
    shared_colorscale : bool
        Compute vmin/vmax across all maps (one shared colorbar). For combined
        (cx+sc) plots, the cortex and subcortex panels of one map always share
        a scale; this flag controls sharing across maps.
    symmetric_cmap : bool or "auto"
        Center color limits at 0. True → RdBu_r, False → viridis (unless
        cmap is set explicitly). "auto" (default) detects from the data:
        symmetric if values span both sides of zero, sequential otherwise.
    colorbar : bool
        Show colorbar. When shared, one horizontal bar is placed at the
        bottom center of the figure.
    colorbar_label : str
        Title string displayed above the colorbar. Empty string (default)
        means no title.
    colorbar_inset : list of float, optional
        Position of the colorbar axes as ``[x0, y0, width, height]`` in
        parent-axes coordinates. Defaults to ``[1.02, 0.15, 0.02, 0.7]``
        for glass brain and ``[1.04, 0.25, 0.02, 0.5]`` for surface/slice.
    ncols : int
        Number of map columns in the subplot grid.
    title : str, list, or bool, optional
        Map title above each brain. ``"auto"`` (default) uses the map's index
        label for tabular input and shows no title for NIfTI/GIfTI image input
        (where no meaningful label is available). Pass a string, a list of
        strings (one per map), or ``False``/``None`` to disable.
    title_fontsize : float or str, optional
        Font size of the map titles, in points or as a matplotlib size name
        (``"large"``, ...). Defaults to ``"large"``. Useful when many maps share one
        row and the figure is shown small (e.g. on slides). A ``"fontsize"`` key
        in *title_kwargs* takes precedence.
    hspace : float
        Vertical spacing between map rows (passed to GridSpec/subplots).
    wspace : float, optional
        Horizontal spacing between map columns (fraction of axes width). Defaults
        to 0.1 for glass/slice and 0.02 for surface; auto-increased for multi-column
        layouts to leave room for per-column colorbars.
    figsize : tuple, optional
        Figure size in inches. Auto-computed if None.
    fig : matplotlib.Figure, optional
        Existing figure to draw into.
    axes : list of matplotlib.Axes, optional
        Axes to draw into, one per map (must match the layout). Without *fig*, the
        figure of the first axes is used.
    title_kwargs : dict, optional
        Extra keyword arguments passed to ``fig.text()`` for the title.
        Standard matplotlib text params (``fontsize``, ``color``, etc.) are
        accepted; defaults are ``{"fontsize": "large", "fontweight": "bold"}``.
        A special ``"y"`` key sets the title y-position as a fraction of the
        axes height (default: ``0.92`` inside the axes for surface, ``1.02``
        above for others).
    verbose : bool
        Enable verbose logging.
    **kwargs
        Extra keyword arguments forwarded to the underlying nilearn function
        (``plot_surf_stat_map``, ``plot_glass_brain``, or ``plot_stat_map``
        depending on *kind*).

    Returns
    -------
    fig : matplotlib.Figure
    axes_list : list of matplotlib.Axes
    """
    from matplotlib.gridspec import GridSpec
    set_log(lgr, verbose)
    lgr.warning("Brain plotting in NiSpace is experimental. "
                "If things look off, feel free to raise a GitHub issue!")

    if views is None:
        views = ["left_lateral", "left_medial", "right_medial", "right_lateral"]

    # -- detect input mode and normalise --
    import nibabel as _nib
    import pathlib as _pl

    def _load_gifti_arr(x):
        if isinstance(x, np.ndarray):
            return x.astype(np.float32)
        img = _nib.load(str(x)) if not isinstance(x, _nib.GiftiImage) else x
        return img.darrays[0].data.astype(np.float32)

    _is_nifti_like = isinstance(data, _nib.Nifti1Image) or (
        isinstance(data, (str, _pl.Path)) and str(data).endswith((".nii", ".nii.gz"))
    )
    _is_nifti_list = (
        isinstance(data, list) and len(data) > 0
        and (isinstance(data[0], _nib.Nifti1Image)
             or (isinstance(data[0], (str, _pl.Path))
                 and str(data[0]).endswith((".nii", ".nii.gz"))))
    )
    _is_gifti_pair = isinstance(data, tuple) and len(data) == 2
    _is_gifti_list = (
        isinstance(data, list) and len(data) > 0
        and isinstance(data[0], tuple) and len(data[0]) == 2
    )

    _parc_is_gifti_input = (
        isinstance(parcellation, (_nib.GiftiImage, tuple))
        or (isinstance(parcellation, (str, _pl.Path))
            and str(parcellation).endswith((".gii", ".gii.gz")))
    )

    if _is_nifti_like or _is_nifti_list:
        _img_mode = "nifti"
    elif _is_gifti_pair or _is_gifti_list:
        _img_mode = "gifti"
    else:
        _img_mode = None  # tabular

    # -- validate parcellation / image combination --
    if _img_mode is None and parcellation is None:
        raise ValueError(
            "'parcellation' is required when 'data' is a tabular array. "
            "Pass a Parcellation object or a parcellation name/path."
        )
    if _img_mode is not None and parcellation is not None:
        raise ValueError(
            "Set parcellation=None when passing a NIfTI or GIfTI image directly. "
            "'parcellation' is only used for tabular (parcellated) input."
        )

    # tabular normalisation
    if _img_mode is None:
        if isinstance(data, pd.Series):
            data = pd.DataFrame([data.values], index=[data.name or "map"], columns=data.index)
        elif isinstance(data, np.ndarray):
            data = pd.DataFrame(np.atleast_2d(data))
        elif not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(np.atleast_2d(np.asarray(data)))

    # -- validate / load parcellation (tabular path only) --
    if _img_mode is None:
        from .core.parcellation import Parcellation as _Parc
        if not isinstance(parcellation, _Parc):
            if isinstance(parcellation, str):
                from .datasets import _check_parcellation, fetch_parcellation as _fp
                try:
                    _name = _check_parcellation(parcellation, force_str=True, raise_not_found=True)
                    parcellation = _fp(parcellation=_name)
                except (ValueError, AssertionError):
                    try:
                        parcellation = _Parc.from_path(source=parcellation, space=space)
                    except Exception as _e:
                        raise ValueError(
                            f"'{parcellation}' is neither a NiSpace library parcellation "
                            "nor a valid file path. Available library parcellations: "
                            f"{', '.join(k for k in parcellation_lib if 'alias' not in parcellation_lib[k])}"
                        ) from _e
            elif isinstance(parcellation, (_pl.Path, _nib.Nifti1Image, _nib.GiftiImage, tuple)):
                try:
                    parcellation = _Parc.from_path(source=parcellation, space=space)
                except Exception as _e:
                    raise ValueError(
                        f"Could not load parcellation from path/image: {_e}"
                    ) from _e
            else:
                raise TypeError(
                    "'parcellation' must be a Parcellation instance or a parcellation "
                    f"name/path, not {type(parcellation).__name__}."
                )

        if data.empty:
            raise ValueError("'data' is empty.")
        if not np.issubdtype(data.values.dtype, np.number):
            raise ValueError(
                f"'data' must contain numeric values, got dtype '{data.values.dtype}'."
            )
        _n_parc = len(parcellation._labels) if parcellation._labels is not None else None
        if _n_parc is not None and data.shape[1] != _n_parc:
            raise ValueError(
                f"'data' has {data.shape[1]} columns but parcellation "
                f"'{parcellation._name}' has {_n_parc} parcels."
            )
        if _n_parc is not None:
            # match parcels by label, never by column position
            from .utils.utils import _align_parcel_columns
            data = _align_parcel_columns(
                lgr, data, parcellation._labels, "brainplot 'data'",
                ref=f"parcellation '{parcellation._name}'" if parcellation._name else "the parcellation",
                labels_generated=getattr(parcellation, "_labels_generated", False))
        _all_nan = data.isnull().all(axis=1)
        if _all_nan.any():
            _bad = list(data.index[_all_nan])
            lgr.warning(f"brainplot: {len(_bad)} map(s) are all-NaN and will appear blank: {_bad}")

        n_maps           = len(data)
        _parc_is_combined = parcellation._is_combined
    else:
        n_maps            = 0  # set below after image preprocessing
        _parc_is_combined = False

    # -- parse level; handle kind="combined" alias --
    level = _parse_level(level)
    # kind="combined" is an alias for level=("cx","sc")
    if kind == "combined" and level is None:
        level = ("cx", "sc")
        kind = None
    # For wholebrain, kind/space may be tuples "cx_kind+sc_kind"
    _cx_kind_explicit = _sc_kind_explicit = None
    if level == ("cx", "sc"):
        _kind_parsed = _parse_tuple_param(kind, "kind")
        if isinstance(_kind_parsed, tuple):
            _cx_kind_explicit, _sc_kind_explicit = _kind_parsed
            kind = "combined"
        elif _kind_parsed is not None:
            kind = _kind_parsed  # single string → used for both
        # else kind=None → auto below
        _space_parsed = _parse_tuple_param(space, "space")
        if isinstance(_space_parsed, tuple):
            space = _space_parsed[0]   # cx space (used for surf_space resolution)
            _sc_space_explicit = _space_parsed[1]
        else:
            _sc_space_explicit = space
    else:
        _sc_space_explicit = space

    # Level flags (set once parcellation is loaded, which it is by now for tabular)
    _level_cx_from_combined = (level == "cx" and _img_mode is None and _parc_is_combined)
    _level_sc_from_combined = (level == "sc" and _img_mode is None and _parc_is_combined)
    # Pre-compute cx split index for combined parcellations (used in colorscale + loop)
    _n_cx_combined = (
        len(parcellation._labels) - parcellation._get_sc_n_parcels()
        if _parc_is_combined and _img_mode is None else None
    )

    if darkness is not None and (isinstance(darkness, bool)
                                 or not isinstance(darkness, (int, float, np.number))
                                 or not 0 <= darkness <= 1):
        raise ValueError(f"'darkness' must be a number between 0 and 1, or None; got {darkness!r}.")

    # -- validate kind and auto-detect for image input --
    _zoom_user_set = zoom is not None
    _kind_user_set = kind is not None
    if kind is None:
        # Level-based auto
        if level == ("cx", "sc"):
            kind = "combined"
        elif level == "sc":
            kind = "glass"
        elif level == "cx" and _img_mode is None and not _parc_is_gifti_input:
            # Prefer surface if parcellation (or cx_surface) has a surface space
            _is_surf_early = lambda s: any(k in s.lower() for k in ("fslr", "fsaverage", "fsa"))
            _cx_surf_available = (
                list(parcellation._cx_surface.keys()) if _parc_is_combined and hasattr(parcellation, "_cx_surface")
                else [s for s in parcellation.spaces if _is_surf_early(s)]
            )
            kind = "surface" if _cx_surf_available else "glass"
        elif _parc_is_gifti_input or _img_mode == "gifti":
            kind = "surface"
        else:
            kind = "glass"

    # post-load: surface-only Parcellation object (no MNI space) → upgrade glass→surface
    if (_img_mode is None and not _kind_user_set and kind == "glass"
            and not any("mni" in s.lower() for s in parcellation.spaces)):
        kind = "surface"
        lgr.info("brainplot: surface-only parcellation → kind auto-set to 'surface'")

    if kind not in ("surface", "glass", "slice", "combined"):
        raise ValueError(
            f"kind={kind!r} must be 'surface', 'glass', 'slice', or 'combined'"
            + ("; per-compartment kinds (tuple or 'cx_kind+sc_kind') need level='wholebrain'."
               if isinstance(kind, (tuple, list)) or "+" in str(kind) else "."))

    # Image input overrides
    if _img_mode == "nifti" and kind in ("surface", "combined"):
        if kind == "combined" and level == ("cx", "sc"):
            pass  # NIfTI combined: keep kind="combined" so is_combined renders cx+sc separately
        else:
            kind = "glass"
            lgr.info("brainplot: NIfTI input → kind auto-set to 'glass'")
    elif _img_mode == "gifti":
        if level == "sc":
            raise ValueError("level='subcortex'/'sc' is not supported for GIfTI (surface) input. "
                             "Surface images are cortical only.")
        if level == ("cx", "sc"):
            lgr.warning("brainplot: GIfTI input with level='wholebrain' → redirecting to level='cx'.")
            level = "cx"
            kind = "surface"
        elif kind != "surface":
            kind = "surface"
            lgr.info("brainplot: GIfTI input → kind auto-set to 'surface'")

    # Combined mode validation
    if kind == "combined":
        if level != ("cx", "sc"):
            level = ("cx", "sc")
        if _img_mode is None and not _parc_is_combined:
            raise ValueError(
                "kind='combined' / level='wholebrain' requires a combined (cx+sc) parcellation "
                f"(e.g. 'Schaefer200+TianS2'). '{parcellation._name}' is not combined."
            )
    if _parc_is_combined and kind == "surface" and not _level_cx_from_combined:
        raise ValueError(
            "kind='surface' is not supported for combined (cx+sc) parcellations. "
            "Use level='cx', kind='combined', kind='glass', or kind='slice'."
        )

    # Auto draw_brain=False, zoom=2.0 for subcortex glass (only when auto-selected)
    _sc_auto_glass = level == "sc" and kind == "glass" and not _kind_user_set

    # is_combined rendering path (cx surface stacked over sc glass)
    is_combined = (level == ("cx", "sc")) and kind == "combined"

    # cx/sc render kinds for combined mode
    if is_combined:
        _cx_kind = _cx_kind_explicit or "surface"
        _sc_kind = _sc_kind_explicit or "glass"
    else:
        _cx_kind = _sc_kind = None

    # default zoom per kind
    if zoom is None:
        if _sc_auto_glass:
            zoom = 2.0
        elif kind == "surface" or (is_combined and _cx_kind == "surface"):
            zoom = 1.5
        else:
            zoom = 1.0
    # default display_mode and cut_coords per kind
    if display_mode is None:
        if kind == "glass":
            display_mode = "lyrz"
        elif kind in ("slice", "combined"):
            display_mode = "z"
        else:
            display_mode = "z"  # surface: unused
    if cut_coords is None and kind == "slice":
        # Use SC-focused axial default when rendering only subcortex
        if level == "sc":
            cut_coords = [-18, -8, 2, 14]
        else:
            cut_coords = 5

    # -- preprocess image inputs / resolve threshold --
    _vol_bg       = 0.0   # background fill for _data_to_volume (tabular path)
    _stat_niis    = None  # list of pre-built NIfTI images  (nifti path)
    _gifti_pairs  = None  # list of (lh_arr, rh_arr) tuples (gifti path)
    _img_all_vals = None  # flat finite array for vmin/vmax  (image paths)

    if _img_mode == "nifti":
        _niis_raw = [data] if _is_nifti_like else data
        _mask_space = space if (space is not None and not isinstance(space, tuple)) else _SPACE_DEFAULT_VOL
        _mask_desc = "cortexmask" if level == "cx" else ("subcortexmask" if level == "sc" else None)
        _stat_niis = []
        _all_arrs  = []
        for _nii_raw in _niis_raw:
            _nii_in = _nib.load(str(_nii_raw)) if not isinstance(_nii_raw, _nib.Nifti1Image) else _nii_raw
            if len(_nii_in.shape) == 4:
                raise ValueError("4D NIfTI is not supported; pass a single 3D volume.")
            if _mask_desc is not None:
                try:
                    _nii_in = apply_mni_mask(_nii_in, _mask_desc, _mask_space)
                    lgr.info(f"brainplot: applied {_mask_desc} from space '{_mask_space}'")
                except Exception as _me:
                    lgr.warning(f"brainplot: could not apply {_mask_desc}: {_me}")
            _arr = _nii_in.get_fdata()
            _all_arrs.append(_arr[np.isfinite(_arr)].flatten())
            _stat_niis.append(new_img_like(_nii_in, np.nan_to_num(_arr, nan=0.0), copy_header=True))
        _img_all_vals = np.concatenate(_all_arrs)
        _finite_nz    = _img_all_vals[_img_all_vals != 0]
        _min_abs      = float(np.min(np.abs(_finite_nz))) if len(_finite_nz) else 0.0
        if threshold == "auto":
            threshold = float(np.float32(_min_abs / 2)) if _min_abs > 0 else None
            lgr.info(f"brainplot: threshold='auto' → {threshold}")
        n_maps = len(_stat_niis)

    elif _img_mode == "gifti":
        _pairs_raw = [data] if _is_gifti_pair else data
        _gifti_pairs = [(_load_gifti_arr(p[0]), _load_gifti_arr(p[1])) for p in _pairs_raw]
        _img_all_vals = np.concatenate([np.concatenate(p) for p in _gifti_pairs])
        _finite_nz  = _img_all_vals[np.isfinite(_img_all_vals) & (_img_all_vals != 0)]
        _min_abs    = float(np.min(np.abs(_finite_nz))) if len(_finite_nz) else 0.0
        if threshold == "auto":
            threshold = float(np.float32(_min_abs / 2)) if _min_abs > 0 else None
            lgr.info(f"brainplot: threshold='auto' → {threshold}")
        # Detect surface resolution from vertex count (same rounding as _img_density_for_neuromaps)
        _gifti_density = f"{int(np.round(_gifti_pairs[0][0].shape[0] / 1000))}k"
        lgr.info(f"brainplot: GIfTI input — {_gifti_pairs[0][0].shape[0]} vertices/hemi → density='{_gifti_density}'")
        n_maps = len(_gifti_pairs)
        plot_contours = False  # no parcellation array available for contours

    else:  # tabular
        if threshold == "auto":
            _vals = data.values.flatten()
            _finite_nz = _vals[np.isfinite(_vals) & (_vals != 0)]
            _min_abs = float(np.min(np.abs(_finite_nz))) if len(_finite_nz) else 0.0
            threshold = float(np.float32(_min_abs / 2)) if _min_abs > 0 else None
            lgr.info(f"brainplot: threshold='auto' → {threshold}")

    # -- resolve spaces --
    def _is_surf(s):  return any(k in s.lower() for k in ("fslr", "fsaverage", "fsa"))
    def _is_mni(s):   return "mni" in s.lower()

    surf_space = mni_space = None

    if _img_mode is None:  # tabular: resolve spaces from parcellation
        if is_combined or _level_cx_from_combined:
            # Resolve cx surface space only when cx will actually be surface-rendered
            _cx_uses_surf = (is_combined and _cx_kind == "surface") or (
                _level_cx_from_combined and kind == "surface"
            )
            if _cx_uses_surf:
                cx_surf_spaces = (list(parcellation._cx_surface.keys())
                                  if (hasattr(parcellation, "_cx_surface") and parcellation._cx_surface)
                                  else [s for s in parcellation.spaces if _is_surf(s)])
                if not cx_surf_spaces:
                    raise ValueError(
                        f"Combined parcellation '{parcellation._name}' has no cx surface data. "
                        f"kind='surface' for cortex requires cx surface registration. "
                        f"Use kind='glass' or kind='slice' instead."
                    )
                _cx_pref = space if (space and not _is_mni(space)) else None
                surf_space = (_cx_pref if _cx_pref in cx_surf_spaces
                              else next((s for s in cx_surf_spaces if "fslr" in s.lower()),
                                        cx_surf_spaces[0]))
            # MNI is always needed for sc (combined) or cx with vol kind
            _need_mni = (is_combined or _level_sc_from_combined
                         or (_level_cx_from_combined and kind in ("glass", "slice")))
            if _need_mni:
                _mni_spaces = [s for s in parcellation.spaces if _is_mni(s)]
                if not _mni_spaces:
                    raise ValueError(
                        f"Combined parcellation '{parcellation._name}' has no MNI space "
                        "for subcortex projection."
                    )
                _sc_space_pref = _sc_space_explicit if (_sc_space_explicit and _is_mni(_sc_space_explicit)) else None
                mni_space = (_sc_space_pref if _sc_space_pref in _mni_spaces
                             else next((s for s in _mni_spaces if "2009" in s), _mni_spaces[0]))
            # a requested space must be one that is drawn (it used to fall back silently)
            _usable = ((cx_surf_spaces if _cx_uses_surf else [])
                       + (_mni_spaces if _need_mni else []))
            _requested = {sp for sp in (space, _sc_space_explicit) if sp is not None}
            _unusable = sorted(_requested - set(_usable))
            if _unusable:
                raise ValueError(
                    f"space={_unusable[0]!r} is not available for what is drawn from "
                    f"parcellation '{parcellation._name}'. Available: {_usable}"
                )

        elif kind == "surface":
            _surf_spaces = [s for s in parcellation.spaces if _is_surf(s)]
            if not _surf_spaces:
                raise ValueError(
                    f"Parcellation '{parcellation._name}' has no surface space. "
                    f"Available: {parcellation.spaces}"
                )
            if space is not None and space not in _surf_spaces:
                raise ValueError(
                    f"space='{space}' not available for parcellation '{parcellation._name}'. "
                    f"Available surface spaces: {_surf_spaces}"
                )
            surf_space = (space if space in _surf_spaces
                          else next((s for s in _surf_spaces if "fslr" in s.lower()),
                                    _surf_spaces[0]))

        else:  # glass / slice (includes _level_sc_from_combined when not combined)
            _mni_spaces = [s for s in parcellation.spaces if _is_mni(s)]
            if not _mni_spaces:
                raise ValueError(
                    f"Parcellation '{parcellation._name}' has no MNI space. "
                    f"Available: {parcellation.spaces}"
                )
            _space_req = _sc_space_explicit if _level_sc_from_combined else space
            if _space_req is not None and _space_req not in _mni_spaces:
                raise ValueError(
                    f"space='{_space_req}' not available for parcellation '{parcellation._name}'. "
                    f"Available MNI spaces: {_mni_spaces}"
                )
            mni_space = (_space_req if _space_req in _mni_spaces
                         else next((s for s in _mni_spaces if "2009" in s), _mni_spaces[0]))

        _primary = mni_space if mni_space is not None else surf_space
        if (_primary is not None
                and _primary in parcellation.spaces
                and parcellation._idc_byhemi_dict.get(_primary) is None):
            parcellation.set_active_space(_primary)

    lgr.info(
        f"brainplot: kind='{kind}', img_mode='{_img_mode}', "
        f"surf_space='{surf_space}', mni_space='{mni_space}', surf_mesh='{surf_mesh}'"
    )

    # -- load surface assets --
    surf_geom = bg_data = medial_data = None
    parc_arr_lh = parc_arr_rh = None

    if kind == "surface" or (is_combined and _cx_kind == "surface"):
        if _img_mode == "gifti":
            # Load geometry at the same resolution as the input data.
            # _gifti_density is e.g. "32k", "10k", "4k" — computed from vertex count above.
            _use_fslr = space is None or "fslr" in (space or "").lower()
            if _use_fslr:
                surf_geom, bg_data, medial_data = _load_fslr_assets(surf_mesh, res=_gifti_density)
            else:
                surf_geom, bg_data, medial_data = _load_fsaverage_assets(surf_mesh, res=_gifti_density)
        else:
            if surf_space and "fslr" in surf_space.lower():
                surf_geom, bg_data, medial_data = _load_fslr_assets(surf_mesh)
            else:
                surf_geom, bg_data, medial_data = _load_fsaverage_assets(surf_mesh)

            if is_combined or _level_cx_from_combined:
                cx_entry = parcellation._cx_surface.get(surf_space)
                if cx_entry is None:
                    raise ValueError(
                        f"No cx surface data for space '{surf_space}'. "
                        f"Available: {list(parcellation._cx_surface.keys())}"
                    )
                if cx_entry.get("image") is None:
                    from .io import load_img as _load_img
                    cx_entry["image"] = _load_img(cx_entry["img_paths"])
                    parcellation._cx_surface[surf_space] = cx_entry
                parc_arr_lh = cx_entry["image"][0].agg_data()
                parc_arr_rh = cx_entry["image"][1].agg_data()
            else:
                parc_img = parcellation.get_image(surf_space)
                parc_arr_lh = parc_img[0].agg_data()
                parc_arr_rh = parc_img[1].agg_data()

        if bg_data is not None:
            bg_data = tuple(_darken_surface_bg(bg, surf.agg_data()[1], darkness)
                            for bg, surf in zip(bg_data, surf_geom))

    # -- load volume assets --
    mni_nii = bg_img_nii = None

    if _img_mode is None and (kind in ("glass", "slice") or is_combined or _level_sc_from_combined):
        mni_nii = parcellation.get_image(mni_space)
        if kind == "slice":
            if bg_img is not None:
                bg_img_nii = bg_img
            else:
                _bg_space = mni_space
                for _desc in ("brain", "T1w"):
                    try:
                        bg_img_nii = fetch_template(_bg_space, desc=_desc, verbose=False)
                        break
                    except Exception:
                        continue
                if bg_img_nii is None:
                    lgr.warning(
                        "Could not auto-fetch MNI background image; "
                        "slice plots will use nilearn's default."
                    )

    elif _img_mode == "nifti" and kind == "slice" and bg_img is None:
        _bg_space = space if space is not None else _SPACE_DEFAULT_VOL
        for _desc in ("brain", "T1w"):
            try:
                bg_img_nii = fetch_template(_bg_space, desc=_desc, verbose=False)
                break
            except Exception:
                continue
        if bg_img_nii is None:
            lgr.warning(
                "Could not auto-fetch MNI background image; "
                "slice plots will use nilearn's default."
            )

    # -- vmin / vmax --
    # combined (cx+sc) maps: each map's limits come from its full row, so the cx and sc
    # panels of one map always share a scale; across maps it follows shared_colorscale
    use_shared   = shared_colorscale
    _global_vmin = _global_vmax = None

    if _img_mode is not None:
        _flat_vals = _img_all_vals
    elif _level_cx_from_combined and _n_cx_combined is not None:
        _flat_vals = data.values[:, :_n_cx_combined].flatten()
    elif _level_sc_from_combined and _n_cx_combined is not None:
        _flat_vals = data.values[:, _n_cx_combined:].flatten()
    else:
        _flat_vals = data.values.flatten()

    # -- resolve symmetric_cmap and cmap --
    if symmetric_cmap == "auto":
        _clean = _flat_vals[np.isfinite(_flat_vals)]
        symmetric_cmap = bool(np.any(_clean < 0) and np.any(_clean > 0))
    if cmap is None:
        cmap = "RdBu_r" if symmetric_cmap else "viridis"

    if use_shared:
        _global_vmin, _global_vmax = _auto_vmin_vmax(
            _flat_vals, symmetric_cmap, vmin, vmax
        )

    # Pre-resolve integer cut_coords to explicit positions so all maps use
    # identical slice locations (nilearn would pick different cuts per image).
    if kind == "slice" and isinstance(cut_coords, int):
        from nilearn.plotting import find_cut_slices as _find_cuts
        _ref_img = (_stat_niis[0] if _img_mode == "nifti"
                    else mni_nii if mni_nii is not None else None)
        if _ref_img is not None:
            cut_coords = list(_find_cuts(_ref_img, direction=display_mode,
                                         n_cuts=cut_coords))
            lgr.info(f"brainplot: cut_coords resolved to {cut_coords}")

    def _vminmax(row_vals):
        if use_shared:
            return _global_vmin, _global_vmax
        return _auto_vmin_vmax(row_vals, symmetric_cmap, vmin, vmax)

    # -- figure layout --
    n_rows_grid  = int(np.ceil(n_maps / ncols))
    n_cols_grid  = min(n_maps, ncols)
    n_views      = len(views)
    if kind == "slice":
        _n_panels = len(cut_coords) if hasattr(cut_coords, "__len__") else int(cut_coords)
    elif kind == "glass":
        _n_panels = len(display_mode)
    elif is_combined:
        # Width follows the cx part exactly as if it were a standalone plot.
        # cx glass always renders "lyrz" (4 panels); cx slice defaults to 5.
        if _cx_kind == "glass":
            _n_panels = 4
        elif _cx_kind == "slice":
            _n_panels = len(cut_coords) if hasattr(cut_coords, "__len__") else 5
        else:  # surface
            _n_panels = n_views
    else:  # surface
        _n_panels = n_views
    _has_shared_cbar = False   # colorbars always shown per-row on the right
    _cbar_h      = 0.0
    if wspace is None:
        _base_wspace = 0.1 if kind in ("glass", "slice") else 0.02
        _wspace = _base_wspace if n_cols_grid == 1 else max(_base_wspace, 0.15)
    else:
        _wspace = wspace
    def _fmt_label(lbl):
        """Format a single label string; prettify PET-style keys."""
        s = str(lbl)
        return _pet_map_label(s) or nice_target_label(s)

    # Normalise title to a per-map list (or None to disable).
    if title in (False, None, ""):
        _titles = None
    elif title == "auto":
        if _img_mode is None:
            _titles = [
                _fmt_label(
                    " | ".join(str(v) for v in idx) if isinstance(idx, tuple) else idx
                )
                for idx in data.index
            ]
        else:
            # volume / gifti input — no meaningful label available
            _titles = None
    elif isinstance(title, (list, tuple)):
        if len(title) != n_maps:
            raise ValueError(
                f"title has {len(title)} entries but {n_maps} maps are being plotted."
            )
        _titles = [_fmt_label(t) for t in title]
    else:
        _titles = [str(title)] * n_maps
    _has_title = _titles is not None
    _multirow = n_rows_grid > 1
    if hspace is None:
        if _has_title and _multirow:
            hspace = 0.05 if kind in ("surface", "combined") else 0.35
        else:
            hspace = -0.1 if kind == "surface" else 0.05

    # Surface titles sit inside the axes; only add extra row height for multi-row.
    if _has_title and _multirow:
        _title_h = 0.3
    else:
        _title_h = 0.0
    if figsize is None:
        if is_combined:
            # Width derived from cx kind, matching the equivalent standalone plot
            _panel_w = 1.8 if _cx_kind == "glass" else (1.4 if _cx_kind == "slice" else 2.0)
        else:
            _panel_w = 1.8 if kind == "glass" else (1.4 if kind == "slice" else 2.0)
        _w = n_cols_grid * _n_panels * _panel_w
        if kind in ("surface", "combined") or is_combined:
            _surf_row_h = 2.2 if n_rows_grid == 1 else 1.8
            if is_combined:
                # Match the notebook reference layout: figsize_h ≈ 3.2".
                # With tight subplots_adjust the cx inset (top 60 %) is ≈ 1.78" tall,
                # very close to the view width (~1.72"), so brains fill it with minimal
                # whitespace. The 10 % cx/sc overlap (y=0.40–0.50) mirrors the notebook.
                _container_h = 3.2 if n_rows_grid == 1 else 3.0
                _h = n_rows_grid * (_container_h + _title_h)
            else:
                _h = n_rows_grid * (_surf_row_h + _title_h)
        else:
            _h = n_rows_grid * (1.8 + _title_h)
        figsize = (_w, _h + _cbar_h)

    if axes is not None:
        # caller provides their own layout — normalise to flat list
        _axes_flat = np.asarray(axes, dtype=object).flatten().tolist()
        _n_expected = n_rows_grid * n_cols_grid
        if len(_axes_flat) != _n_expected:
            raise ValueError(
                f"'axes' has {len(_axes_flat)} elements but the grid requires "
                f"{_n_expected} ({n_rows_grid} rows × {n_cols_grid} cols)."
            )
        if not all(isinstance(a, mpl.axes.Axes) for a in _axes_flat):
            raise TypeError("All elements of 'axes' must be matplotlib Axes instances.")
        if fig is None:
            fig = _axes_flat[0].figure
        _axes_arr = np.array(_axes_flat, dtype=object).reshape(n_rows_grid, n_cols_grid)
        _own_fig  = False
    elif fig is not None and axes is None:
        # caller provided fig only — create axes inside it
        _own_fig = True
        _axes_arr = np.array(
            fig.subplots(n_rows_grid, n_cols_grid,
                         gridspec_kw={"hspace": hspace, "wspace": _wspace})
        ).reshape(n_rows_grid, n_cols_grid)
    else:
        # create everything from scratch
        _own_fig = True
        fig, _axes_arr = plt.subplots(
            n_rows_grid, n_cols_grid,
            figsize=figsize, squeeze=False,
            gridspec_kw={"hspace": hspace, "wspace": _wspace},
        )
        if is_combined:
            # Tight margins so the cx surface inset gets enough physical height.
            _top = 0.90 if _has_title else 0.96
            fig.subplots_adjust(top=_top, bottom=0.03, left=0.02, right=0.88)

    # Resolve default colorbar inset coords per kind
    if colorbar_inset is None:
        if kind == "glass":
            colorbar_inset = [1.02, 0.15, 0.02, 0.7]
        elif is_combined:  # colorbar placed next to sc (lower-right corner)
            colorbar_inset = [1.06, 0.2, 0.025, 0.6]
        elif kind == "slice":
            colorbar_inset = [1.04, 0.2, 0.02, 0.6]
        else:  # surface
            colorbar_inset = [1.04, 0.25, 0.02, 0.5]

    if black_bg:
        fig.patch.set_facecolor("black")

    axes_out = []
    # Colorbars and titles are added after all brains so they render on top.
    _pending_cbars  = []  # [(ax, v_min, v_max)]
    _pending_titles = []  # [(ax, title_str)]

    for i in range(n_maps):
        ri    = i // n_cols_grid
        ci    = i % n_cols_grid

        if _img_mode is None:
            row_vals = data.iloc[i].values.astype(np.float64)
            if _level_cx_from_combined and _n_cx_combined is not None:
                v_min, v_max = _vminmax(row_vals[:_n_cx_combined])
            elif _level_sc_from_combined and _n_cx_combined is not None:
                v_min, v_max = _vminmax(row_vals[_n_cx_combined:])
            else:
                v_min, v_max = _vminmax(row_vals)
        else:
            row_vals = None
            if use_shared:
                v_min, v_max = _global_vmin, _global_vmax
            elif _img_mode == "gifti":
                _map_flat = np.concatenate(_gifti_pairs[i])
                v_min, v_max = _auto_vmin_vmax(_map_flat[np.isfinite(_map_flat)], symmetric_cmap, vmin, vmax)
            else:  # nifti
                _map_arr = _stat_niis[i].get_fdata()
                v_min, v_max = _auto_vmin_vmax(_map_arr[np.isfinite(_map_arr)], symmetric_cmap, vmin, vmax)

        if is_combined:
            # Container axes — invisible; cx and sc rendered as insets within it.
            #   cx: full width, top 60 % (y0=0.40 → top) — mirrors notebook reference
            #   sc: 60 % width, centered (x=(1-0.6)/2=0.20), bottom 50 % (y=0–0.50)
            #   10 % overlap (y=0.40–0.50) is intentional: renderers leave whitespace
            #   so brains don't visually collide
            ax_comb = _axes_arr[ri, ci]
            ax_comb.set_axis_off()
            ax_cx = ax_comb.inset_axes((0.0,  0.40, 1.0,  0.60))
            ax_sc = ax_comb.inset_axes((0.15, 0.0,  0.70, 0.50))
            ax_cx.set_axis_off()
            ax_sc.set_axis_off()
            if black_bg:
                ax_comb.set_facecolor("black")
                ax_cx.set_facecolor("black")
                ax_sc.set_facecolor("black")
            axes_out += [ax_cx, ax_sc]
        else:
            ax_main = _axes_arr[ri, ci]
            ax_main.set_axis_off()
            if black_bg:
                ax_main.set_facecolor("black")
            axes_out.append(ax_main)

        # ---- title (deferred) ----
        if _has_title:
            _pending_titles.append((ax_comb if is_combined else ax_main, _titles[i]))

        # ---- GIfTI passthrough: surface ----
        if _img_mode == "gifti":
            vert_lh, vert_rh = _gifti_pairs[i]
            _render_surf_row(
                ax_main, fig, vert_lh, vert_rh,
                parc_arr_lh, parc_arr_rh,
                surf_geom, bg_data, views,
                cmap, v_min, v_max,
                symmetric_cmap, bg_on_data, threshold, alpha,
                plot_contours, zoom, black_bg=black_bg,
                **kwargs,
            )
            if colorbar:
                _pending_cbars.append((ax_main, v_min, v_max))

        # ---- NIfTI passthrough: glass / slice ----
        elif _img_mode == "nifti":
            _db = False if _sc_auto_glass else draw_brain
            _render_vol_row(
                ax_main, fig, _stat_niis[i], bg_img_nii or bg_img,
                kind, display_mode, cut_coords,
                cmap, v_min, v_max,
                symmetric_cmap, threshold, alpha, draw_cross,
                colorbar=False, dim=dim, draw_brain=_db, zoom=zoom,
                black_bg=black_bg,
                **kwargs,
            )
            if colorbar:
                _pending_cbars.append((ax_main, v_min, v_max))

        # ---- tabular: cx-from-combined ----
        elif _level_cx_from_combined:
            if kind == "surface":
                # cx surface labels are 1-based (label - 1 = 0-based cx position in row_vals)
                _idc_lh_surf = np.trim_zeros(np.unique(parc_arr_lh)).astype(int)
                _idc_rh_surf = np.trim_zeros(np.unique(parc_arr_rh)).astype(int)
                vert_lh, vert_rh = _data_to_surf_verts(
                    row_vals[_idc_lh_surf - 1],
                    row_vals[_idc_rh_surf - 1],
                    parc_arr_lh, parc_arr_rh, medial_data,
                )
                _render_surf_row(
                    ax_main, fig, vert_lh, vert_rh,
                    parc_arr_lh, parc_arr_rh,
                    surf_geom, bg_data, views,
                    cmap, v_min, v_max,
                    symmetric_cmap, bg_on_data, threshold, alpha,
                    plot_contours, zoom, black_bg=black_bg,
                    **kwargs,
                )
            else:  # glass or slice — render only cx labels from MNI volume
                _mni_arr = mni_nii.get_fdata()
                _all_labels = np.trim_zeros(np.unique(_mni_arr))
                _cx_labels = _all_labels[:_n_cx_combined]
                _stat_nii = _data_to_volume(row_vals[:_n_cx_combined], mni_nii, _cx_labels, _vol_bg)
                _render_vol_row(
                    ax_main, fig, _stat_nii, bg_img_nii,
                    kind, display_mode, cut_coords,
                    cmap, v_min, v_max,
                    symmetric_cmap, threshold, alpha, draw_cross,
                    colorbar=False, dim=dim, draw_brain=draw_brain, zoom=zoom,
                    black_bg=black_bg,
                    **kwargs,
                )
            if colorbar:
                _pending_cbars.append((ax_main, v_min, v_max))

        # ---- tabular: surface (non-combined) ----
        elif kind == "surface" and not is_combined:
            idc = parcellation.get_idc_byhemi(surf_space)
            vert_lh, vert_rh = _data_to_surf_verts(
                row_vals[idc["L"]], row_vals[idc["R"]],
                parc_arr_lh, parc_arr_rh, medial_data,
            )
            _render_surf_row(
                ax_main, fig, vert_lh, vert_rh,
                parc_arr_lh, parc_arr_rh,
                surf_geom, bg_data, views,
                cmap, v_min, v_max,
                symmetric_cmap, bg_on_data, threshold, alpha,
                plot_contours, zoom, black_bg=black_bg,
                **kwargs,
            )
            if colorbar:
                _pending_cbars.append((ax_main, v_min, v_max))

        # ---- NIfTI + combined: apply cx/sc masks, render into respective insets ----
        elif is_combined and _img_mode == "nifti":
            _mask_space_nii = (space if (space is not None and not isinstance(space, tuple))
                               else _SPACE_DEFAULT_VOL)
            try:
                _cx_stat = apply_mni_mask(_stat_niis[0], "cortexmask", _mask_space_nii)
            except Exception as _me:
                lgr.warning(f"brainplot: could not apply cortexmask: {_me}")
                _cx_stat = _stat_niis[0]
            try:
                _sc_stat = apply_mni_mask(_stat_niis[0], "subcortexmask", _mask_space_nii)
            except Exception as _me:
                lgr.warning(f"brainplot: could not apply subcortexmask: {_me}")
                _sc_stat = _stat_niis[0]
            # -- cx inset --
            _cx_disp_mode = display_mode if _cx_kind != "glass" else "lyrz"
            _cx_cuts      = cut_coords if _cx_kind == "slice" else None
            _render_vol_row(
                ax_cx, fig, _cx_stat, bg_img_nii if _cx_kind == "slice" else None,
                _cx_kind, _cx_disp_mode, _cx_cuts,
                cmap, v_min, v_max,
                symmetric_cmap, threshold, alpha, draw_cross,
                colorbar=False, dim=dim, draw_brain=draw_brain, zoom=zoom,
                black_bg=black_bg, **kwargs,
            )
            # -- sc inset --
            _sc_zoom      = 2.0 if not _zoom_user_set else zoom
            _sc_disp_mode = display_mode if _sc_kind != "glass" else "lyrz"
            _sc_cuts = (
                (cut_coords if cut_coords is not None else [-18, -8, 2, 14])
                if _sc_kind == "slice" else None
            )
            _render_vol_row(
                ax_sc, fig, _sc_stat, bg_img_nii if _sc_kind == "slice" else None,
                _sc_kind, _sc_disp_mode, _sc_cuts,
                cmap, v_min, v_max,
                symmetric_cmap, threshold, alpha, draw_cross,
                colorbar=False, dim=dim, draw_brain=False, zoom=_sc_zoom,
                fit_views=_sc_kind == "glass" and not _zoom_user_set,
                black_bg=black_bg, **kwargs,
            )
            if colorbar:
                _pending_cbars.append((ax_sc, v_min, v_max))

        # ---- tabular: combined cx + sc (flexible kinds) ----
        elif is_combined:
            _n_cx_c = _n_cx_combined  # already computed above
            _mni_arr    = mni_nii.get_fdata()
            _all_labels = np.trim_zeros(np.unique(_mni_arr))
            # -- cx inset --
            if _cx_kind == "surface":
                # surface labels are 1-based (label - 1 = 0-based cx position)
                _idc_lh_surf = np.trim_zeros(np.unique(parc_arr_lh)).astype(int)
                _idc_rh_surf = np.trim_zeros(np.unique(parc_arr_rh)).astype(int)
                vert_lh, vert_rh = _data_to_surf_verts(
                    row_vals[_idc_lh_surf - 1],
                    row_vals[_idc_rh_surf - 1],
                    parc_arr_lh, parc_arr_rh, medial_data,
                )
                _render_surf_row(
                    ax_cx, fig, vert_lh, vert_rh,
                    parc_arr_lh, parc_arr_rh,
                    surf_geom, bg_data, views,
                    cmap, v_min, v_max,
                    symmetric_cmap, bg_on_data, threshold, alpha,
                    plot_contours, zoom, black_bg=black_bg,
                    **kwargs,
                )
            else:  # glass or slice for cx
                _cx_labels    = _all_labels[:_n_cx_c]
                _cx_stat      = _data_to_volume(row_vals[:_n_cx_c], mni_nii, _cx_labels, _vol_bg)
                _cx_disp_mode = display_mode if _cx_kind != "glass" else "lyrz"
                _cx_cuts      = cut_coords if _cx_kind == "slice" else None
                _render_vol_row(
                    ax_cx, fig, _cx_stat, bg_img_nii,
                    _cx_kind, _cx_disp_mode, _cx_cuts,
                    cmap, v_min, v_max,
                    symmetric_cmap, threshold, alpha, draw_cross,
                    colorbar=False, dim=dim, draw_brain=draw_brain, zoom=zoom,
                    black_bg=black_bg,
                    **kwargs,
                )
            # -- sc inset --
            _sc_labels    = _all_labels[_n_cx_c:]
            _sc_stat      = _data_to_volume(row_vals[_n_cx_c:], mni_nii, _sc_labels, _vol_bg)
            _sc_zoom      = 2.0 if not _zoom_user_set else zoom
            _sc_disp_mode = display_mode if _sc_kind != "glass" else "lyrz"
            # SC-specific axial default: 4 cuts covering key subcortical structures
            _sc_cuts = (
                (cut_coords if cut_coords is not None else [-18, -8, 2, 14])
                if _sc_kind == "slice" else None
            )
            _render_vol_row(
                ax_sc, fig, _sc_stat, bg_img_nii if _sc_kind == "slice" else None,
                _sc_kind, _sc_disp_mode, _sc_cuts,
                cmap, v_min, v_max,
                symmetric_cmap, threshold, alpha, draw_cross,
                colorbar=False, dim=dim, draw_brain=False, zoom=_sc_zoom,
                fit_views=_sc_kind == "glass" and not _zoom_user_set,
                black_bg=black_bg,
                **kwargs,
            )
            if colorbar:
                # Colorbar anchored to ax_sc (lower-right corner of combined layout);
                # cx inset never carries its own colorbar
                _pending_cbars.append((ax_sc, v_min, v_max))

        # ---- tabular: glass / slice (non-combined) ----
        else:
            _mni_arr    = mni_nii.get_fdata()
            _all_labels = np.trim_zeros(np.unique(_mni_arr))
            if _level_sc_from_combined:
                # Render only the sc portion of data using sc parcel labels
                _n_cx = len(parcellation._labels) - parcellation._get_sc_n_parcels()
                _sc_labels = _all_labels[_n_cx:]
                _stat_nii  = _data_to_volume(row_vals[_n_cx:], mni_nii, _sc_labels, _vol_bg)
            else:
                _stat_nii = _data_to_volume(row_vals, mni_nii, _all_labels, _vol_bg)
            _db = False if _sc_auto_glass else draw_brain
            _zm = zoom  # already set to 2.0 for _sc_auto_glass in zoom resolution block
            _render_vol_row(
                ax_main, fig, _stat_nii, bg_img_nii,
                kind, display_mode, cut_coords,
                cmap, v_min, v_max,
                symmetric_cmap, threshold, alpha, draw_cross,
                colorbar=False, dim=dim, draw_brain=_db, zoom=_zm,
                black_bg=black_bg,
                **kwargs,
            )
            if colorbar:
                _pending_cbars.append((ax_main, v_min, v_max))

    # Add colorbars last so they render on top of all brain axes (important for
    # multi-column layouts where adjacent brains would otherwise cover them).
    # Bake alpha into the colorbar colormap so it matches the rendered data.
    import matplotlib.colors as _mcolors
    _cbar_cmap = cmap
    if alpha is not None and float(alpha) != 1.0:
        _a = float(alpha)
        _cmap_obj = (mpl.colormaps[cmap] if isinstance(cmap, str)
                     else cmap if isinstance(cmap, _mcolors.Colormap)
                     else _mcolors.LinearSegmentedColormap.from_list("_c", cmap))
        _rgba = _cmap_obj(np.linspace(0, 1, 256))
        _rgba[:, 3] = _a
        _cbar_cmap = _mcolors.ListedColormap(_rgba)

    for (_cax_ax, _vmin, _vmax) in _pending_cbars:
        _norm = mpl.colors.Normalize(vmin=_vmin, vmax=_vmax)
        _sm   = plt.cm.ScalarMappable(cmap=_cbar_cmap, norm=_norm)
        _sm.set_array([])
        _pos  = _cax_ax.get_position()
        _cax  = fig.add_axes([
            _pos.x1 + (colorbar_inset[0] - 1.0) * _pos.width,
            _pos.y0 + colorbar_inset[1] * _pos.height,
            colorbar_inset[2] * _pos.width,
            colorbar_inset[3] * _pos.height,
        ])
        fig.colorbar(_sm, cax=_cax)
        if black_bg:
            _cax.yaxis.set_tick_params(color="white", labelcolor="white")
            for _sp in _cax.spines.values():
                _sp.set_edgecolor("white")
        if colorbar_label:
            _cax.set_title(colorbar_label, fontsize="medium",
                           color="white" if black_bg else "black")

    # Add titles last so they render on top of all brain axes.
    # y is expressed as a fraction of the axes height added to the axes top.
    # Surface/glass: 1.02 in single-row; surface bumps to 1.05 in multi-row.
    # Slice: 1.06 (single and multi) — more white space above slice panels.
    if kind == "surface":
        _title_y = 1.05 if _multirow else 1.02
        _title_va = "top"
    elif kind == "slice":
        _title_y = 1.06
        _title_va = "bottom"
    else:  # glass
        _title_y = 1.02
        _title_va = "bottom"
    _title_kw = {"fontsize": "large" if title_fontsize is None else title_fontsize,
                 "fontweight": "bold"}
    if black_bg:
        _title_kw["color"] = "white"
    if title_kwargs:
        _title_kw.update(title_kwargs)
    _title_y_override = _title_kw.pop("y", None)
    # Anchor titles to what is actually drawn: surface renders leave empty space inside
    # their axes, so a title placed relative to the axes box floats far above the brain.
    # Measure drawn content once (draw without rendering) and place titles a few points
    # above it; fall back to the axes-relative position if nothing measurable is found.
    _content_tops = {}
    if _title_y_override is None and _pending_titles:
        try:
            fig.draw_without_rendering()
            for (_tax, _) in _pending_titles:
                _content_tops[id(_tax)] = _drawn_top(fig, _tax)
        except Exception:
            _content_tops = {}
    _title_pad = mtransforms.offset_copy(fig.transFigure, fig=fig, y=6, units="points")
    for (_tax, _tstr) in _pending_titles:
        if str(_title_kw.get("fontweight", "")) in ("bold", "heavy", "extra bold", "black"):
            _tstr = _bold_math(_tstr)
        _pos = _tax.get_position()
        _top = _content_tops.get(id(_tax))
        if _top is not None:
            fig.text(_pos.x0 + _pos.width / 2, _top, _tstr, ha="center", va="bottom",
                     transform=_title_pad, **_title_kw)
            continue
        _ty = _pos.y0 + (_title_y_override if _title_y_override is not None else _title_y) * _pos.height
        fig.text(
            _pos.x0 + _pos.width / 2, _ty, _tstr,
            ha="center", va=_title_va,
            **_title_kw,
        )

    # -- hide unused subplot cells --
    if _own_fig and _axes_arr is not None:
        for j in range(n_maps, n_rows_grid * n_cols_grid):
            _axes_arr[j // n_cols_grid, j % n_cols_grid].set_visible(False)

    return fig, axes_out