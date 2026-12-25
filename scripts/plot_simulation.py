"""Plot simulated returns and the true scale exp(h).

Run from the project root:  python3 -m scripts.plot_simulation
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.simulate import simulate_returns

OUTPUT_PATH = Path("figures/simulated_returns.png")
LINE_COLOR = "#257de0"
INK = "#191919"
SECONDARY_INK = "#666666"
GRID_COLOR = "#e7e7e7"


def style_axis(ax: plt.Axes, ylabel: str) -> None:
    """Give an axis a light grid and quiet labels."""
    ax.set_ylabel(ylabel, color=SECONDARY_INK)
    ax.tick_params(colors=SECONDARY_INK)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_simulation(returns: np.ndarray, h: np.ndarray, path: Path) -> None:
    """Save a two-panel plot: daily returns above, true scale exp(h) below."""
    days = np.arange(len(returns))
    fig, (ax_r, ax_s) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax_r.plot(days, returns * 100, color=LINE_COLOR, linewidth=1)
    ax_r.axhline(0, color="#c2c2c2", linewidth=0.8)
    style_axis(ax_r, "Daily return (%)")
    ax_r.set_title("Simulated data: returns and the true scale that generated them",
                   color=INK, loc="left")

    ax_s.plot(days, np.exp(h) * 100, color=LINE_COLOR, linewidth=2)
    style_axis(ax_s, "True scale exp(h) (%)")
    ax_s.set_xlabel("Day", color=SECONDARY_INK)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    returns, h = simulate_returns()
    plot_simulation(returns, h, OUTPUT_PATH)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
