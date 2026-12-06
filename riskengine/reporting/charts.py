"""Static charts for the daily report (matplotlib, embedded as PNG).

Colour rules used throughout:
  books        fixed categorical order - Generation, LNG, Origination, Prop
  gain / loss  blue / red (a diverging pair, so they read as opposites)
  VaR lines    dark grey, so they sit behind the data rather than compete with it
"""
import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

BOOK_COLOURS = {"Generation": "#257de0", "LNG": "#f47230", "Origination": "#00b894", "Prop": "#f2a600"}
GAIN, LOSS = "#257de0", "#ec4647"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
})

EUR_M = mticker.FuncFormatter(lambda v, _: f"{v / 1e6:,.1f}m".replace(".0m", "m"))


def legend_above(ax, ncol=3):
    """Legend in a row above the plot so it never sits on top of the data."""
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol, fontsize=8, handlelength=1.6)


def to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def explain_waterfall(components):
    """components: ordered Series of P&L by explain component, in EUR."""
    comps = components[components.abs() > 1.0]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    running = 0.0
    labels = list(comps.index) + ["Total"]
    for i, (name, v) in enumerate(comps.items()):
        ax.bar(i, v, bottom=running, color=GAIN if v >= 0 else LOSS, width=0.6)
        running += v
    ax.bar(len(comps), running, color=INK_2, width=0.6)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.yaxis.set_major_formatter(EUR_M)
    ax.set_ylabel("EUR")
    ax.set_title("Today's P&L explain")
    ax.grid(axis="x", visible=False)
    return to_base64(fig)


def pnl_vs_var(var_history):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    pnl = var_history["actual_pnl"].fillna(0.0)
    ax.bar(var_history.index, pnl, color=np.where(pnl >= 0, GAIN, LOSS), width=0.8)
    ax.plot(var_history.index, -var_history["hist_var_99"], color=INK, linewidth=1.5, label="-VaR 99% historical")
    ax.plot(var_history.index, -var_history["param_var_99"], color=INK_2, linewidth=1.5, linestyle="--",
            label="-VaR 99% parametric")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.yaxis.set_major_formatter(EUR_M)
    ax.set_title("Actual daily P&L against the previous VaR level", pad=24)
    legend_above(ax, 2)
    fig.autofmt_xdate()
    return to_base64(fig)


def backtest_chart(frame, label):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(frame.index, frame["pnl"], color="#9dc8f7", width=1.0, label="Hypothetical P&L")
    ax.plot(frame.index, -frame["var"], color=INK, linewidth=1.5, label=f"-VaR 99% ({label})")
    exc = frame[frame["exception"]]
    ax.scatter(exc.index, exc["pnl"], color=LOSS, s=28, zorder=3, edgecolor="white", linewidth=1.5,
               label=f"Exception ({len(exc)})")
    ax.yaxis.set_major_formatter(EUR_M)
    ax.set_title(f"VaR backtest - {label}, last {len(frame)} days", pad=24)
    legend_above(ax, 3)
    fig.autofmt_xdate()
    return to_base64(fig)


def pnl_distribution(pnl, var, es):
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.hist(pnl, bins=60, color="#84b9f3", edgecolor="white", linewidth=0.5)
    ax.axvline(-var, color=INK, linewidth=1.5)
    ax.axvline(-es, color=LOSS, linewidth=1.5, linestyle="--")
    top = ax.get_ylim()[1]
    ax.text(-var, top * 0.95, "  VaR 99%", color=INK, va="top", fontsize=8)
    ax.text(-es, top * 0.80, "ES 97.5%  ", color=INK, va="top", ha="right", fontsize=8)
    ax.xaxis.set_major_formatter(EUR_M)
    ax.set_ylabel("Scenarios")
    ax.set_title("Historical simulation: distribution of 1-day P&L on today's book")
    return to_base64(fig)


def stress_bars(stress):
    s = stress.sort_values("pnl")
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(s) + 0.9))
    ax.barh(s["scenario"], s["pnl"], color=np.where(s["pnl"] >= 0, GAIN, LOSS), height=0.6)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.xaxis.set_major_formatter(EUR_M)
    ax.set_title("Stress P&L on today's book")
    ax.grid(axis="y", visible=False)
    return to_base64(fig)


def mtm_history(summary):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    wide = summary.pivot(index="date", columns="book", values="value")
    books = [b for b in BOOK_COLOURS if b in wide]
    for book in books:
        ax.plot(wide.index, wide[book], color=BOOK_COLOURS[book], linewidth=2, label=book)

    # Direct labels at the line ends, nudged apart so they never sit on top of each other.
    ends = sorted(((wide[b].iloc[-1], b) for b in books))
    span = wide[books].max().max() - wide[books].min().min()
    gap = 0.07 * span if span else 1.0
    placed = []
    for y, b in ends:
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(b, (wide.index[-1], y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK, annotation_clip=False)
    ax.yaxis.set_major_formatter(EUR_M)
    ax.set_title("Book value (open MtM + realised) by book", pad=24)
    legend_above(ax, 4)
    fig.autofmt_xdate()
    return to_base64(fig)


def forward_curves(curve_table, settings):
    cols = list(curve_table.columns)
    fig, axes = plt.subplots(1, len(cols), figsize=(11, 2.3))
    x = curve_table.index.to_timestamp()
    for ax, c in zip(axes, cols):
        ax.plot(x, curve_table[c], color=GAIN, linewidth=2)
        ax.set_title(f"{c} ({settings['commodities'][c]['price_unit']})", fontsize=9)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b-%y"))
    fig.tight_layout()
    return to_base64(fig)
