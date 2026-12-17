"""Utility for reading .hst AthenaK output."""

# =============================================================
# Modules.
# =============================================================
# Import necessary standard libaries.
import re
import os
import warnings
from collections.abc import Callable
from pathlib import Path

# Import third-party libraries.
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# KPlot utility.
from kplot.utils.catalog import load_file, load_file_segments
from kplot.utils.constants import MSUN_TO_MS
from kplot.utils.plotting import COLORS, STYLE
from kplot.utils.style import _style, _DIM, _CYAN, _BOLD


# =============================================================
# Helpers.
# =============================================================
def column(name: str) -> Callable[[dict], np.ndarray]:
  """A history column as is."""
  return lambda data: data[name]


def rel_change(name: str) -> Callable[[dict], np.ndarray]:
  """Relative change |q(t) / q(0) - 1| of a history column."""
  return lambda data: np.abs(data[name] / data[name][0] - 1.0)


# =============================================================
# AthenaK file templates.
# =============================================================
# AthenaK file name (CHANGE if code changes convention).
HISTORY_FILE = "{jobname}.{kind}.hst"
HST_PLOT_MAP = {
  "user": [
    (r"$\rho_\mathrm{max}$", column("rho-max"), True),
    (r"$\alpha_\mathrm{min}$", column("alpha-min"), False),
  ],
  "mhd" : [
    (r"$|\Delta M_b / M_b|$", rel_change("mass"), True),
    (r"$|\Delta (DY_e) / (DY_e)|$", rel_change("scal-0"), True),
  ],
  "z4c.user": [
    (r"$||\mathcal{C}||_2$", column("C-norm2"), True),
    (r"$||\mathcal{H}||_2$", column("H-norm2"), True),
    (r"$||\mathcal{M}||_2$", column("M-norm2"), True),
    (r"$||\Theta||_2$", column("Theta-norm"), True),
  ]
}


# =============================================================
# History class.
# =============================================================
# Define the History class.
class History:
  """
  A class to handle history output data from AthenaK.
  """

  def __init__(self, simpath: str, jobname: str, 
               kind: str, batchtools: bool = True,
               raw: bool = False, path: str | Path | None = None) -> None:
    """
    Initialize the History class with path to the history output file.

    Parameters:
    simpath     (str): Path to the simulation directory.
    jobname     (str): Name of the job.
    kind        (str): Which history file to load.
    batchtools (bool): Whether batchtools segments are present.
    raw        (bool): If True, do not prune file to remove stale data from
                       previous runs.
    path        (str): Explicit history file (overrides the segments).
    """
    self.path         = path
    self.batchtools   = batchtools
    self.simpath      = simpath
    self.jobname      = jobname
    self.kind         = kind
    self.history_data = None
    self.prefix       = Path(simpath).resolve().name

    # Load the history data.
    self.load_history_data(raw)


  @classmethod
  def from_file(cls, path: str | Path, raw: bool = False) -> "History":
    """
    Create a History from one <job>.<kind>.hst file.

    Parameters:
    path (str): Path to the history file.
    raw (bool): If True, do not prune file to remove stale data from
                previous runs.

    Returns:
    The History holding the data of this file.
    """
    path = Path(path)
    jobname, _, kind = path.name.removesuffix(".hst").partition(".")
    return cls(str(path.parent), jobname, kind, batchtools=False, raw=raw, path=path)


  def load_history_data(self, raw: bool = False) -> None:
    """
    Load the history data from the specified path into self.history_data.
    (Adapted from ~/athenak/vis/python/athena_read.py)

    Parameters:
    raw (bool): If True, do not prune file to remove stale data from
                previous runs.

    Returns:
    None.
    """
    if self.path is not None:
      self.history_data = load_file(self.path, lambda p: self._read_history_file(p, raw))
      return

    name  = HISTORY_FILE.format(jobname=self.jobname, kind=self.kind)
    self.history_data = load_file_segments(self.simpath, name, lambda p: self._read_history_file(p, raw),
                                           self.batchtools)
    
  @staticmethod
  def _read_history_file(path: str, raw: bool = False) -> dict:
    """
    Read one history file into a {column: data} dict.

    Parameters:
    path (str): Path to the history file.
    raw (bool): If True, do not prune file to remove stale data from
                previous runs.

    Returns:
    dict holding {column: data}.
    """
    if not os.path.exists(path):
      raise FileNotFoundError(f"History file not found at: {path}")

    # Read data from the specified path.
    with open(path, 'r') as data_file:
      # Find headers.
      header_found = False
      multiple_headers = False
      header_location = None
      line = data_file.readline()
      while len(line) > 0:
        if line == '# Athena++ history data\n':
          if header_found:
            multiple_headers = True
          else:
            header_found = True
          header_location = data_file.tell()
        line = data_file.readline()
      if multiple_headers:
        warnings.warn('Multiple headers found; using most recent data')
      if header_location is None:
        raise RuntimeError('Could not find header! Check your file.')

      # Parse headers.
      data_file.seek(header_location)
      header = data_file.readline()
      data_names = re.findall(r'\[\d+\]=(\S+)', header)
      if len(data_names) == 0:
        raise RuntimeError('Could not parse header! Check your file.')

      # Prepare dictionary of results.
      data = {}
      for name in data_names:
        data[name] = []

      # Read data
      for line in data_file:
        vals = line.split()
        if len(vals) < len(data_names):
          continue
        for name, val in zip(data_names, vals):
          data[name].append(float(val))

    # Finalize data
    for key, val in data.items():
      data[key] = np.array(val)
    if not raw:
      branches_removed = False
      while not branches_removed:
        branches_removed = True
        for n in range(1, len(data['time'])):
          if data['time'][n] <= data['time'][n-1]:
            branch_index = np.where((data['time'][:n] >=
                                     data['time'][n]))[0][0]
            for key, val in data.items():
              data[key] = np.concatenate((val[:branch_index],
                                          val[n:]))
            branches_removed = False
            break

    return data


  @mpl.rc_context(STYLE)
  def plot_history(self, output_path: Path, merger_time: float | None = None) -> None:
    """
    Plot all panels of HST_PLOT_MAP for this history file.

    Parameters:
    output_path (str): Path where to store the plot.
    merger_time (float): Time of merger [Msun].

    Returns:
    None.
    """
    if self.history_data is None:
      print(f"  {_style('$', _DIM)} Skipping {_style(self.kind, _BOLD)} history plot: no data!")
      return
    data = self.history_data

    # Evaluate panels.
    panels = []
    for ylabel, func, logy in HST_PLOT_MAP.get(self.kind, []):
      try:
        panels.append((ylabel, func(data), logy))
      except KeyError as e:
        print(f"  {_style('$', _DIM)} Skipping panel {_style(ylabel, _BOLD)}: no column {e} in the {_style(self.kind, _BOLD)} history!")
    if not panels:
      print(f"  {_style('$', _DIM)} Skipping {_style(self.kind, _BOLD)} history plot: nothing to plot!")
      return

    t = (data["time"] - (merger_time or 0.0)) * MSUN_TO_MS
    xlabel = r"$t$ [ms]" if merger_time is None else r"$t - t_\mathrm{mrg}$ [ms]"

    nrows = len(panels)
    fig, axes = plt.subplots(nrows, 1, figsize=(6, 2.5 * nrows), sharex=True, layout="compressed",
                             squeeze=False)
    axes = axes[:, 0]
    for i, (ax, (ylabel, values, logy)) in enumerate(zip(axes, panels)):
      if logy:
        values = np.where(values > 0, values, np.nan)
        ax.set_yscale("log")
      ax.plot(t, values, color=COLORS[i])
      ax.set_xlim(t[0], t[-1])
      ax.set_ylabel(ylabel)
    
    axes[-1].set_xlabel(xlabel)
    
    hst_fig = output_path / f"{self.prefix}_history_{self.kind}.png"
    fig.savefig(hst_fig, dpi=150)
    plt.close(fig)
    print(f"  {_style('$', _DIM)} Wrote {_style(hst_fig, _CYAN)}...")