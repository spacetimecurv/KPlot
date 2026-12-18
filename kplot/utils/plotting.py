"""Small plotting helpers shared by the analysis scripts."""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
from typing import Callable
import shutil

# KPlot utility.
from kplot.utils.constants import MSUN_TO_MS
from kplot.utils.style import _style, _DIM, _CYAN


# =============================================================
# Plotting style.
# =============================================================
# Shared colors.
COLORS = ['#66C2A5', '#D55E00', '#3B82F6', '#F2A69B', '#E76F51',
          '#A7C7E7', '#00796B', '#009E73', '#E69F00', '#F0A860']

# Check if Latex is missing.
_HAS_TEX = all(shutil.which(prog) for prog in ("latex", "dvipng"))

# Style shared by all line plots.
STYLE = {
  "xtick.labelsize"    : 16,
  "ytick.labelsize"    : 16,
  "axes.labelsize"     : 16,
  "xtick.direction"    : "in",
  "ytick.direction"    : "in",
  "xtick.top"          : True,
  "ytick.right"        : True,
  "xtick.major.size"   : 10,
  "xtick.minor.size"   : 6,
  "xtick.minor.visible": True,
  "ytick.major.size"   : 10,
  "ytick.minor.size"   : 6,
  "ytick.minor.visible": True,
  "text.usetex"        : _HAS_TEX,
  "font.family"        : "Computer Modern Serif" if _HAS_TEX else "serif",
  "mathtext.fontset"   : "cm",
  "legend.fontsize"    : 14,
  "lines.linewidth"    : 1.5,
  "figure.titlesize"     : 14,

}


# =============================================================
# Plotting helpers.
# =============================================================
def time_axis(t_merger: float = None) -> tuple[Callable, str]:
  """
  (t [M_sun] -> plot time [ms], x label), relative to t_merger if given.

  Parameters:
  t_merger (float): merger time in code units.

  Returns:
  tuple with a callable function for shifting the time array to
  the respective fix point and the y-axis label.
  """
  t0 = 0.0 if t_merger is None else t_merger
  label = r'$t$ [ms]' if t_merger is None else r'$t - t_\mathrm{mrg}$ [ms]'
  return (lambda t: (t - t0) * MSUN_TO_MS), label


def savefig(fig, path: str, tight: bool = True) -> None:
  """
  Wrapper function for saving matplotlib figures.

  Parameters:
  fig (plt.figure): matplotlib figure object.
  path       (str): path where figure should be stored.
  tight     (bool): whether to have a tight layout.

  Returns: None
  """

  import matplotlib.pyplot as plt
  if tight:
    fig.tight_layout()
  fig.savefig(path, dpi=150, bbox_inches='tight')
  plt.close(fig)
  print(f'  {_style("$", _DIM)} Saved {_style(path, _CYAN)}...')
