"""Utility for handling AthenaK tracker files."""

# =============================================================
# Modules.
# =============================================================
# Import necessary standard libaries.
import re
import warnings
from pathlib import Path

# Import necessary third-party libraries.
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# KPlot utility.
from kplot.utils.catalog import load_file, load_file_segments
from kplot.utils.plotting import COLORS, STYLE
from kplot.utils.style import _style, _DIM, _BOLD, _CYAN


# =============================================================
# AthenaK file templates.
# =============================================================
# AthenaK file name (CHANGE if code changes convention).
TRACKER_FILE = "{jobname}.co_{index}.txt"


# =============================================================
# Tracker class.
# =============================================================
# Define the horizon finder class.
class Tracker:
  """
  A class to handle AthenaK's tracker files.
  """

  def __init__(self, simpath: str, jobname: str, batchtools: bool = True,
               path: str | Path | None = None, index: int = 0) -> None:
    """
    Point the class to the tracker files, i.e. <job>.co_0/1.txt.

    Parameters:
    simpath (str): Path to the simulation directory.
    jobname (str): Name of the job.
    batchtools (bool): Whether batchtools segments are present.
    path (str): Explicit tracker file (overrides the segments).
    index (int): Key of the explicit file in tracker_data.
    """
    self.path         = path
    self.index        = index
    self.simpath      = simpath
    self.jobname      = jobname
    self.batchtools   = batchtools
    self.prefix       = Path(simpath).resolve().name
    self.tracker_data = None

    # Load the data.
    self.load_tracker_data()


  @classmethod
  def from_file(cls, path: str | Path, index: int = 0) -> "Tracker":
    """
    Create a Tracker from one tracker file.

    Parameters:
    path (str): Path to the tracker file.
    index (int): Key under which the data is stored in tracker_data.

    Returns:
    The Tracker holding the data of this file.
    """
    path    = Path(path)
    jobname = path.name.rsplit(".co_", 1)[0]
    return cls(str(path.parent), jobname, batchtools=False, path=path, index=index)


  @staticmethod
  def _read_tracker_file(path: str) -> dict:
    """
    Read one tracker file into a {column: data} dict.

    Parameters:
    path (str): Path to the tracker file.

    Returns:
    dict holding {column: data}.
    """
    with open(path) as f:
      name    = f.readline().lstrip("#").strip()
      headers = re.findall(r'\d+:([^\s]+)', f.readline())
      rows    = [l for l in f if not l.startswith("#") and len(l.split()) >= len(headers)]

    with warnings.catch_warnings():
      warnings.simplefilter('ignore') # empty tracker files
      data = np.loadtxt(rows, ndmin=2).reshape(-1, len(headers))
    
    return {"object": name, **{h: data[:,i] for i, h in enumerate(headers)}}


  # Load the tracker data.
  def load_tracker_data(self) -> None:
    """
    Load the tracker data from the specified file paths into self.tracker_data.

    Returns:
    None.
    """
    if self.path is not None:
      self.tracker_data = {self.index: load_file(self.path, self._read_tracker_file)}
      return

    data = {}
    for k in (0, 1):
      name = TRACKER_FILE.format(jobname=self.jobname, index=k)
      d = load_file_segments(self.simpath, name, self._read_tracker_file, self.batchtools)
      if d is not None:
        data[k] = d
    self.tracker_data = data or None


  # Find tracker position for tracker 'ico' at time t.
  def tracker_pos(self, ico: int | str, t: float) -> tuple[float, float, float]:
    """
    Find the tracker position for tracker 'ico' closest to
    target time t.

    Parameters:
    ico (int): Tracker object, either 0 or 1.
    t (float): Target time t.

    Returns:
    Tracker position (x, y, z) at target time.
    """
    # Tracker data for selected object.
    d = self.tracker_data[int(ico)]

    # Find the closest time to target.
    i = np.argmin(abs(d["time"] - t))
    best = (d["time"][i], (d["x"][i], d["y"][i], d["z"][i]))
    if abs(best[0] - t) > 1.0:
      print(f"  {_style('$', _DIM)} Warning: tracker {_style(ico, _BOLD)} nearest time is {best[0]:.1f}, not {t}")

    return best[1]


  # Plot the tracker data.
  @mpl.rc_context(STYLE)
  def plot_tracker(self, output_path: Path) -> None:
    """
    Simple function to plot the tracker points in time on the xy-plane.

    Parameters:
    output_path (Path): Path where to store the plot.

    Returns:
    None.
    """
    if self.tracker_data is None:
      print(f"  {_style('$', _DIM)} Skipping tracker plot: no data!")
      return
    
    fig, ax = plt.subplots(figsize=(6, 6), layout='compressed')
    for k, d in self.tracker_data.items():
      ax.plot(d["x"], d["y"], color=COLORS[k + 1], lw=1.0, label=d["object"])
    
    # Plot the data.
    ax.set_xlabel(r'$x~[\mathrm{M}_\odot]$')
    ax.set_ylabel(r'$y~[\mathrm{M}_\odot]$')
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False)
    tracker_fig = output_path / f"{self.prefix}_tracker.png"
    fig.savefig(tracker_fig, dpi=150)
    plt.close(fig)
    print(f"  {_style('$', _DIM)} Wrote {_style(tracker_fig, _CYAN)}...")


  # Calculate the eccentricity from tracker data.
  @mpl.rc_context(STYLE)
  def calc_eccentricity(self, output_path: Path, d_range: tuple = (0.95, 0.7)) -> float | None:
    """
    Compute the residual eccentricity from tracker data.

    Parameters:
    output_path (Path): Path where to store the plot.
    d_range (tuple): Fit window starts, where the distance first drops below these 
                     fractions of the initial distance.

    Returns:
    Median eccentricity of the good fits; None if there are none.
    """
    if self.tracker_data is None or len(self.tracker_data) < 2:
      print(f"  {_style('$', _DIM)} Skipping eccentricity: needs both trackers!")
      return None

    co0, co1   = self.tracker_data[0], self.tracker_data[1]
    t, i0, i1  = np.intersect1d(co0["time"], co1["time"], return_indices=True)
    dx, dy, dz = (co0[x][i0] - co1[x][i1] for x in ("x", "y", "z"))
    d     = np.sqrt(dx**2 + dy**2 + dz**2)
    phase = np.unwrap(np.arctan2(dy, dx))

    # Fit window.
    t_min, t_max = (t[d < f * d[0]][0] if (d < f * d[0]).any() else t[-1] for f in d_range)

    # Fit d = S0 + A0*t + A1*t^2/2 - B/w*cos(w*t + phi) (arXiv:1507.07100) in five windows.
    # CHANGE the windows if needed.
    fits = []
    for lo, hi in ((0.0, 1.0), (0.0, 0.9), (0.0, 0.8), (0.1, 1.0), (0.2, 1.0)):
      idx = np.flatnonzero((t >= t_min + lo * (t_max - t_min)) & (t <= t_min + hi * (t_max - t_min)))
      norb = abs(phase[idx[-1]] - phase[idx[0]]) / (2 * np.pi) if idx.size > 10 else 0.0
      if norb < 1.0:
        continue
      idx = idx[::max(1, idx.size // 1000)]
      tf, df = t[idx], d[idx]

      # Linear fit for each trial frequency w.
      w_orb = 2 * np.pi * norb / (tf[-1] - tf[0])
      scan  = []
      for w in np.linspace(0.5, 1.2, 71) * w_orb:
        A = np.stack([np.ones_like(tf), tf, tf**2 / 2, np.cos(w * tf), np.sin(w * tf)], axis=1)
        c = np.linalg.lstsq(A, df, rcond=None)[0]
        scan.append((np.sqrt(np.mean((A @ c - df)**2)), np.hypot(c[3], c[4]) / d[0], w / w_orb, A @ c))
      best = int(np.argmin([s[0] for s in scan]))
      good = 0 < best < len(scan) - 1 # reject w at the edge
      fits.append((tf, *scan[best], good))

    ecc = [e for _, _, e, _, _, good in fits if good]
    res = float(np.median(ecc)) if ecc else None
    txt = f"{res:.5f} (min {min(ecc):.5f}, max {max(ecc):.5f})" if ecc else "no good fit"
    print(f"  {_style('$', _DIM)} Eccentricity: {_style(txt, _BOLD)}")

    # Write the file.
    with open(output_path / f"{self.prefix}_eccentricity.txt", "w") as f:
      f.write(f"# Eccentricity: {txt}\n# 1:t_min 2:t_max 3:e 4:w/w_orb 5:rms 6:good\n")
      for tf, rms, e, w, _, good in fits:
        f.write(f"{tf[0]:.2f} {tf[-1]:.2f} {e:.6f} {w:.3f} {rms:.3e} {int(good)}\n")

    # Plot the data and fits.
    fig, ax = plt.subplots(figsize=(8, 5), layout="compressed")
    show = t <= 1.1 * t_max
    ax.plot(t[show], d[show], color="black", lw=3.0, alpha=0.3, label="Data")
    for i, (tf, _, e, _, fit, good) in enumerate(fits):
      ax.plot(tf, fit, color=COLORS[i], lw=1.2, ls="-" if good else ":",
              label=f"{tf[0]:.0f}-{tf[-1]:.0f}: " + (f"$e={e:.4f}$" if good else "rejected"))
    ax.set_xlabel(r"$t~[\mathrm{M}_\odot]$")
    ax.set_ylabel(r"$d_\mathrm{coord}~[\mathrm{M}_\odot]$")
    ax.set_xlim(np.min(t[show]), np.max(t[show]))
    ax.legend(frameon=False)
    ecc_fig = output_path / f"{self.prefix}_eccentricity.png"
    fig.savefig(ecc_fig, dpi=150)
    plt.close(fig)
    print(f"  {_style('$', _DIM)} Wrote {_style(ecc_fig, _CYAN)}...")

    return res


# =============================================================
# RefineTracker class.
# =============================================================
# Define RefineTracker class.
class RefineTracker:
  """
  Small wrapper class taking tracker refinement parameters
  and determining whether a certain block will be refined.
  """
  def __init__(self, c: list, r: float, level: int) -> None:
    """
    Initialize RefineTracker class.

    Parameters:
    c    (list): Current tracker position.
    r   (float): Tracker refinement radius.
    level (int): Tracker 'reflevel'.
    """
    self.c, self.r, self.level = np.asarray(c, float), r, level


  # Whether a MeshBlock with bounds will be refined by tracker.
  def hits(self, lo: np.ndarray, hi: np.ndarray) -> bool:
    """
    Determines whether a block with bounds 'lo' and 'hi'
    will be refined based on the current tracker position and
    tracker radius.

    Parameters:
    lo (np.ndarray): Lower corner of the block.
    hi (np.ndarray): Upper corner of the block.

    Returns:
    True if the block is refined by this tracker.
    """
    p = np.clip(self.c, lo, hi)
    inside = np.all((self.c >= lo) & (self.c <= hi))
    return np.sum((p - self.c)**2) < self.r**2 or inside
