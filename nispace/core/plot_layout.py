"""Shared style and layout of NiSpace's statistical plots (categorical plot, heatmap): font sizes,
title, axis and tick labels, the colorbar, and the legend column beside the axes.

One base font size per figure; everything else derives from it:

- title: 1.2x, left-aligned
- axis labels, tick labels, legend section titles, colorbar label: 1.0x
- legend entry labels, colorbar tick labels: 0.9x

The legend is a column of titled sections ``(title, rows, horizontal)``; a row is
``(handle, label)``, where the handle is either an offsetbox (drawn as is, e.g. a heatmap cell
that follows the cell size) or any matplotlib legend handle (rendered by matplotlib's legend
handlers, so lines, markers, patches and tuples work as in ``ax.legend``). The colorbar sits right
of the axes, top-aligned; the legend goes below it, into a second column when it would reach
below the axes and their x tick labels, and with its sections side by side when it is still too
tall.
"""

import numpy as np
import matplotlib as mpl
import matplotlib.transforms as mtransforms

import logging
lgr = logging.getLogger(__name__)

TITLE_SCALE = 1.2
ENTRY_SCALE = 0.9
LEGEND_SECTION_SEP = 1.8        # gap between legend sections, in units of the font size
LEGEND_GID = "nispace-legend"   # gid of the legend offsetbox (find it in ax.artists)
COLORBAR_GID = "nispace-colorbar"
SIG_SYMBOLS = ("☆", "★")        # uncorrected only / corrected


def base_fontsize(fontsize=None):
    """`fontsize` in points, or the rc default font size."""
    if fontsize:
        return float(fontsize)
    return mpl.font_manager.FontProperties(size=mpl.rcParams["font.size"]).get_size_in_points()


def p_label(mc_method=None):
    """Math-text label for a p-value, e.g. "$p_{\\mathrm{fdr‐bh}}$". "_" and "-" in
    `mc_method` become a Unicode hyphen (U+2010): math-text renders "-" as a minus sign,
    even inside \\mathrm."""
    if not mc_method:
        return r"$p_{\mathrm{uncorrected}}$"
    sub = mc_method.replace("_", "‐").replace("-", "‐")
    return rf"$p_{{\mathrm{{{sub}}}}}$"


def significance_rows(corrected, uncorrected, has_corrected, mc_method=None, alpha=0.05):
    """[(symbol, label), ...] of the significance legend: ★ corrected first, then ☆
    uncorrected; "(uncorr.)" only when corrected p-values exist."""
    rows = []
    if corrected:
        rows.append((SIG_SYMBOLS[1], f"{p_label(mc_method)} < {alpha:g}"))
    if uncorrected:
        rows.append((SIG_SYMBOLS[0], f"$p$ < {alpha:g}" + (" (uncorr.)" if has_corrected else "")))
    return rows


def style_axes(ax, fontsize, title=None):
    """Axis labels and tick labels at `fontsize`; `title` (if given) left-aligned at 1.2x."""
    ax.tick_params(labelsize=fontsize)
    ax.xaxis.label.set_fontsize(fontsize)
    ax.yaxis.label.set_fontsize(fontsize)
    if title:
        set_title(ax, title, fontsize)


def set_title(ax, title, fontsize):
    """Left-aligned title at 1.2x `fontsize` (replaces a centred one)."""
    ax.set_title("")
    ax.set_title(title, loc="left", fontsize=fontsize * TITLE_SCALE)


def inch_transform(ax):
    """Inches relative to the top-right corner of `ax` (lazy: follows the axes)."""
    return ax.figure.dpi_scale_trans + mtransforms.ScaledTranslation(1, 1, ax.transAxes)


def _handle_box(handle, fontsize, legend, handler_map):
    """An offsetbox for one legend handle: offsetboxes as they are; other handles drawn by
    matplotlib's legend handler for their type, in a box of the usual legend handle size."""
    from matplotlib.offsetbox import DrawingArea, OffsetBox
    if handle is None or isinstance(handle, OffsetBox):
        return handle
    hmap = {**mpl.legend.Legend.get_default_handler_map(), **(handler_map or {})}
    handler = mpl.legend.Legend.get_legend_handler(hmap, handle)
    if handler is None:
        lgr.critical_raise(f"No legend handler for {type(handle).__name__}.", TypeError)
    box = DrawingArea(mpl.rcParams["legend.handlelength"] * fontsize,
                      mpl.rcParams["legend.handleheight"] * fontsize, 0, 0)
    handler.legend_artist(legend, handle, fontsize, box)
    return box


def _n_lines(text):
    return str(text).count("\n") + 1 if text else 0


def _box_h(box):
    return 0.0 if box is None else box.height


def _section_height_estimate(section, fontsize):
    """Estimated height (inches) of one legend section, for backends without a renderer:
    title, rows (handle or label, whichever is taller; a horizontal section: one row of handles
    plus a label line)."""
    title, rows, horizontal = section
    lab_pt = fontsize * ENTRY_SCALE * 1.2
    h = _n_lines(title) * fontsize * 1.2 + (2 if title else 0)
    if horizontal:
        h += max(_box_h(b) for b, _ in rows) + 2 + max(_n_lines(l) for _, l in rows) * lab_pt + 2
    else:
        h += sum(max(_box_h(b), _n_lines(l) * lab_pt) + 2 for b, l in rows)
    return h / 72


def _section_block(section, fontsize):
    """One legend section as an offsetbox: title, then its rows (a horizontal section puts its
    entries in one row, each label below its handle)."""
    from matplotlib.offsetbox import HPacker, TextArea, VPacker
    title, rows, horizontal = section
    entry = dict(fontsize=fontsize * ENTRY_SCALE)
    children = [TextArea(title, textprops=dict(fontsize=fontsize))] if title else []
    if horizontal:
        children.append(HPacker(children=[
            VPacker(children=[box, TextArea(label, textprops=entry)],
                    align="center", pad=0, sep=2)
            for box, label in rows], align="bottom", pad=0, sep=fontsize * 0.5))
    for box, label in ([] if horizontal else rows):
        children.append(TextArea(label, textprops=entry) if box is None else
                        HPacker(children=[box, TextArea(label, textprops=entry)],
                                align="center", pad=0, sep=4))
    return VPacker(children=children, align="left", pad=0, sep=2)


def _pack_columns(heights, gap, limit):
    """Sections (in order) into the fewest columns of height <= `limit` (inches, with `gap`
    between sections): a new column starts when the next section would not fit; a section
    taller than `limit` gets a column of its own."""
    columns, cur, cur_h = [], [], 0.0
    for i, h in enumerate(heights):
        add = h + (gap if cur else 0.0)
        if cur and cur_h + add > limit:
            columns.append(cur)
            cur, cur_h, add = [], 0.0, h
        cur.append(i)
        cur_h += add
    return columns + [cur] if cur else columns


def legend_column(ax, blocks, columns, xy, fontsize):
    """Draw the section `blocks` in `columns` (lists of block indices, left to right; one
    column: a VPacker, several: an HPacker of VPackers), upper-left corner at `xy` (inches from
    the top-right corner of `ax`)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, VPacker
    cols = [VPacker(children=[blocks[i] for i in c], align="left", pad=0,
                    sep=fontsize * LEGEND_SECTION_SEP) for c in columns]
    child = cols[0] if len(cols) == 1 else HPacker(children=cols, align="top", pad=0,
                                                    sep=fontsize * 1.5)
    legend = AnchoredOffsetbox(loc="upper left", pad=0, borderpad=0, frameon=False, child=child,
                               bbox_to_anchor=xy, bbox_transform=inch_transform(ax))
    legend.set_gid(LEGEND_GID)
    ax.add_artist(legend)
    return legend


def _label_length(cax, renderer):
    """Length (inches) of the rotated colorbar label of `cax` (0 without label or renderer)."""
    label = cax.yaxis.label
    if renderer is None or not label.get_text():
        return 0.0
    return label.get_window_extent(renderer).height / cax.figure.dpi


def _fit_colorbar_label(cb, cbar_h):
    """A colorbar label longer than the bar goes on two lines: before a bracket, else at the
    space nearest its middle."""
    text = cb.ax.yaxis.label.get_text()
    try:
        renderer = cb.ax.figure.canvas.get_renderer()
    except Exception:   # no renderer (unusual backends): keep the label
        return
    if "\n" in text or _label_length(cb.ax, renderer) <= cbar_h:
        return
    if " (" in text:
        i = text.index(" (")
    else:
        spaces = [i for i, c in enumerate(text) if c == " "]
        if not spaces:
            return
        i = min(spaces, key=lambda s: abs(s - len(text) / 2))
    cb.ax.yaxis.label.set_text(text[:i] + "\n" + text[i + 1:])


def side_legend(ax, sections, fontsize, cmap=None, norm=None, colorbar_label=None,
                colorbar_kwargs=None, cax=None, label_band=True, handler_map=None):
    """Colorbar and legend right of `ax`, top-aligned with it.

    The legend goes below the colorbar if it fits above the bottom of the axes (and, with
    `label_band`, of their x tick labels); otherwise right of the colorbar, from the top, in as
    few columns as fit that height (sections are never split).

    Parameters
    ----------
    sections : list of (title, rows, horizontal)
        Legend sections; rows are (handle, label) with an offsetbox, a matplotlib legend
        handle, or None (a text-only row). Empty sections are dropped.
    cmap, norm : optional
        Colormap and normalization of the colorbar (none if `cmap` is None).
    cax : matplotlib.axes.Axes, optional
        Axes for the colorbar; default: a new one right of `ax`.
    handler_map : dict, optional
        Extra legend handlers for the handles in `sections`.

    Returns
    -------
    (cax, legend) : colorbar axes (or None), legend offsetbox (or None).
    """
    fig = ax.figure
    pad, cbar_w = 0.15, 0.15
    ax_h = ax.get_position().height * fig.get_figheight()   # inches (at creation)
    cbar_h = float(np.clip(ax_h, 1.0, 1.5))
    own_cax = False
    if cmap is not None:
        if cax is None:
            cax = ax.inset_axes((pad, -cbar_h, cbar_w, cbar_h), transform=inch_transform(ax))
            own_cax = True
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                          **(colorbar_kwargs or {}))
        cb.outline.set_visible(False)
        cax.tick_params(length=2, width=0.5, labelsize=fontsize * ENTRY_SCALE)
        cax.set_gid(COLORBAR_GID)
        if colorbar_label:
            cb.set_label(colorbar_label, fontsize=fontsize, rotation=90, labelpad=4)
            if own_cax:
                _fit_colorbar_label(cb, cbar_h)
    else:
        cax = None

    sections = [(t, r, h) for t, r, h in sections if r]
    if not sections:
        return cax, None
    dummy = mpl.legend.Legend(ax, [], [], fontsize=fontsize * ENTRY_SCALE)
    sections = [(t, [(_handle_box(b, fontsize * ENTRY_SCALE, dummy, handler_map), l)
                     for b, l in r], h) for t, r, h in sections]
    gap = fontsize * LEGEND_SECTION_SEP / 72

    # the room: axes top down to the bottom of the x tick labels
    try:
        renderer = fig.canvas.get_renderer()
        ax_box = ax.get_window_extent(renderer)
        lab_y0 = ax.xaxis.get_tightbbox(renderer).y0 if label_band else ax_box.y0
        room = (ax_box.y1 - min(lab_y0, ax_box.y0)) / fig.dpi
    except Exception:   # no renderer (unusual backends): estimate
        renderer = None
        room = ax_h
    room = max(room, cbar_h if own_cax else 0.0) + 0.05

    def measure(secs):
        blocks = [_section_block(sec, fontsize) for sec in secs]
        if renderer is None:
            return blocks, [_section_height_estimate(sec, fontsize) for sec in secs]
        for b in blocks:
            b.set_figure(fig)
        return blocks, [b.get_bbox(renderer).height / fig.dpi for b in blocks]

    blocks, heights = measure(sections)
    # a (vertical) section taller than the room: its rows in several columns, continued under a
    # blank title line (rows stay aligned with the first column)
    if any(h > room and not hz and len(r) > 1 for (_, r, hz), h in zip(sections, heights)):
        split = []
        for (t, r, hz), h in zip(sections, heights):
            if h <= room or hz or len(r) < 2:
                split.append([(t, r, hz)])
                continue
            for k in range(2, len(r) + 1):
                m = int(np.ceil(len(r) / k))
                parts = [(t if i == 0 else " ", r[i:i + m], False)
                         for i in range(0, len(r), m)]
                if max(measure(parts)[1]) <= room:
                    break
            split.append(parts)
        sections = [p for parts in split for p in parts]
        blocks, heights = measure(sections)
    total = sum(heights) + gap * (len(heights) - 1)

    # below the colorbar, or below its label where that is longer than the bar (centred on it)
    below = cbar_h / 2 + max(cbar_h, _label_length(cax, renderer)) / 2 + 0.3 if own_cax else 0.0
    if below + total <= room:                 # one column (below the colorbar, if any)
        return cax, legend_column(ax, blocks, [list(range(len(blocks)))], (pad, -below),
                                  fontsize)
    x = pad
    if cax is not None:      # right of the colorbar incl. tick labels and its label
        try:
            x = (cax.get_tightbbox(renderer).x1 - ax.get_window_extent(renderer).x1) / fig.dpi \
                + 0.25
        except Exception:   # no renderer (unusual backends): estimate
            x = pad + cbar_w + (5 * 0.6 * fontsize * 0.9 + fontsize * 1.6) / 72 + 0.3
    return cax, legend_column(ax, blocks, _pack_columns(heights, gap, room), (x, 0.0), fontsize)


def legend_texts(ax):
    """All texts of the shared legend of `ax` (titles and labels), in drawing order; without
    the blank title lines of a section continued in another column."""
    out = []
    for a in ax.artists:
        if a.get_gid() == LEGEND_GID:
            out += [t.get_text() for t in a.findobj(mpl.text.Text) if t.get_text().strip()]
    return out
