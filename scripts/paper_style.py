"""Shared style for paper figures ("Paper-ready figures" in AGENTS.md). Import it in every paper figure script."""
from __future__ import annotations

import math

import numpy as np

TEXT_WIDTH_IN = 6.7
DPI = 300
PAPER_RC = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,  # cmr10 has no minus sign glyph
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "lines.linewidth": 1.0, "lines.markersize": 3, "legend.frameon": False,
    "figure.constrained_layout.use": True, "savefig.dpi": DPI, "figure.dpi": DPI,
}
# Okabe-Ito error-type colours, plus a marker/line style per type so figures read in grayscale.
TYPE_COLOR = dict(amp="#0072B2", phase="#D55E00", noise="#009E73", none="#7F7F7F")
TYPE_MARKER = dict(amp="o", phase="s", noise="^", none="D")
TYPE_NAME = dict(amp="amplitude", phase="phase", noise="noise")
WIDTHS = {6.7: r"\linewidth", 4.4: r".66\linewidth", 3.3: r".49\linewidth"}


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(PAPER_RC)
    return plt


def plain(v):
    """Plain decimal text of a tick value (no exponent)."""
    return np.format_float_positional(float(v), trim="-")


def plain_log(axis, ticks):
    """Log axis with plain-number labels at the given ticks and unlabelled minor ticks."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: plain(v)))
    axis.set_minor_formatter(NullFormatter())


def log_ticks(lo, hi, steps=(1, 2, 5)):
    return [m * 10 ** e for e in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
            for m in steps if lo <= m * 10 ** e <= hi]


def panel_letter(ax, s, x=0.0, y=1.01, ha="left", va="bottom"):
    """9 pt bold panel letter (bold through mathtext: cmr10 has no bold face)."""
    ax.text(x, y, rf"$\mathbf{{({s})}}$", transform=ax.transAxes, ha=ha, va=va, fontsize=9)


def save(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def check_png(path, w_in, h_in):
    """Pixel size must be exactly inches x 300 (no tight bbox, no rescaling)."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", (0, 0))
    ok = abs(w - w_in * DPI) <= 1 and abs(h - h_in * DPI) <= 1 and round(dpi[0]) == DPI
    return dict(px=[w, h], inches=[w / DPI, h / DPI], dpi=round(dpi[0]), ok=ok,
                includegraphics=rf"\includegraphics[width={WIDTHS.get(w_in, f'{w_in}in')}]{{figures/{path.stem}.png}}")
