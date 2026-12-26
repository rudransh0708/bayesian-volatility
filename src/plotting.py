"""Colours and axis styling shared by the plotting scripts."""

from pathlib import Path

import matplotlib.pyplot as plt

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
SECONDARY_INK = "#666666"
GRID_COLOR = "#e7e7e7"
BASELINE_COLOR = "#c2c2c2"


def style_axis(ax: plt.Axes, ylabel: str) -> None:
    """Give an axis a light grid and quiet labels."""
    ax.set_ylabel(ylabel, color=SECONDARY_INK)
    ax.tick_params(colors=SECONDARY_INK)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save a figure at 150 dpi, creating the folder if needed, and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
