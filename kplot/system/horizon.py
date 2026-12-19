"""Utility for handling AthenaK apparent horizon (fastflow) output."""

# =============================================================
# Modules.
# =============================================================
# Import necessary standard libaries.
import re
import os
from pathlib import Path

# Import necessary third-party libraries.
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# KPlot utility.
from kplot.utils.catalog import merge_segments, segment_files, load_file, load_file_segments
from kplot.utils.constants import MSUN_TO_MS
from kplot.utils.plotting import COLORS, STYLE
from kplot.utils.style import _style, _DIM, _CYAN


# =============================================================
# AthenaK file templates.
# =============================================================
# AthenaK file name (CHANGE if code changes convention).
HORIZON_SUMMARY = "{jobname}.horizon_summary_{index}.txt"
HORIZON_SHAPE   = "{jobname}.horizon_shape_{index}.txt"
HORIZON_NCOLS   = 17


# =============================================================
# HorizonFinder class.
# =============================================================
# Define the horizon finder class.
class HorizonFinder:
  """
  A class to handle output from the AthenaK horizon finder.
  """

  def __init__(self, simpath: str,
               jobname: str, index: int = 0,
               batchtools: bool = True,
               path: str | Path | None = None) -> None:
    """
    Initialize the HorizonFinder with the path to the horizon file.

    Parameters:
    simpath (str): Path to the simulation directory.
    jobname (str): Name of the job.
    index   (int): Which CO object to use.
    batchtools (bool): Whether batchtools segments are present.
    path       (str): Explicit horizon summary file (overrides the segments).
    """
    self.path         = path
    self.batchtools   = batchtools
    self.simpath      = simpath
    self.jobname      = jobname
    self.index        = index
    self.horizon_data = None
    self.shape_paths  = []
    self.shape_times  = None
    self._shape_locs  = None
    self.prefix       = Path(simpath).resolve().name

    # Load the data.
    self.load_horizon_data()


  @classmethod
  def from_file(cls, path: str | Path) -> "HorizonFinder":
    """
    Create a HorizonFinder from one horizon summary file.

    Parameters:
    path (str): Path to the horizon summary file.

    Returns:
    The HorizonFinder holding the data of this file.
    """
    path  = Path(path)
    match = re.fullmatch(HORIZON_SUMMARY.format(jobname="(.+)", index=r"(\d+)"), path.name)
    jobname, index = (match[1], int(match[2])) if match else (path.stem, 0)
    return cls(str(path.parent), jobname, index, batchtools=False, path=path)


  @staticmethod
  def _read_horizon_file(path: str) -> dict:
    """
    Read one horizon summary file into a {column: data} dict.

    Parameters:
    path (str): Path to the horizon file.

    Returns:
    dict holding {column: data}.
    """
    if not os.path.exists(path):
      raise FileNotFoundError(f"Horizon file not found at: {path}")

    # Find the headers.
    with open(path) as f:
      headers = re.findall(r'\d+:(\S+?)(?=\d+:|\s|$)', f.readline())
      rows    = [l for l in f if not l.startswith('#') and len(l.split()) >= len(headers)]
      
    # Read the data.
    data = np.loadtxt(rows, usecols=range(len(headers)), ndmin=2)
    return {name: data[:,i] for i, name in enumerate(headers)}


  def load_horizon_data(self) -> None:
    """
    Load the horizon data from the specified file path into self.horizon_data.

    Returns:
    None.
    """
    if self.path is not None:
      self.horizon_data = load_file(self.path, self._read_horizon_file)
      return

    name  = HORIZON_SUMMARY.format(jobname=self.jobname, index=self.index)
    self.horizon_data = load_file_segments(self.simpath, name, self._read_horizon_file,
                                           self.batchtools)

  @staticmethod
  def _read_shape_index(path: str, i: int) -> dict:
    """
    Time and file position of every entry in shape file number i.

    Parameters:
    path (str): Path to the shape file.
    i    (int): Number of the shape file.

    Returns:
    dict with the time array, the file, and offset.
    """
    times, offsets = [], []
    with open(path, 'rb') as f:
      pos, t = 0, None
      for line in f:
        pos += len(line)
        if line.startswith(b'#'):
          t = float(line.split(b'Time =')[1])
        elif t is not None:
          times.append(t)
          offsets.append(pos - len(line))
          t = None
    
    return {"time": np.array(times, dtype=float),
            "file": np.full(len(times), i, dtype=int),
            "offset": np.array(offsets, dtype=int)}


  def load_shape_index(self) -> None:
    """
    Index the horizon shape files: the time and file position of every entry.

    Returns:
    None.
    """
    name  = HORIZON_SHAPE.format(jobname=self.jobname, index=self.index)
    paths = segment_files(self.simpath, name, self.batchtools)
    index = merge_segments([self._read_shape_index(p, i) for i, p in enumerate(paths)])
    if not index["time"].size:
      raise ValueError("No horizon shape entries found.")

    self.shape_paths = paths
    self.shape_times = index["time"]
    self._shape_locs = (index["file"], index["offset"])


  def shape_coeffs(self, time: float) -> np.ndarray:
    """
    Y_lm coefficients of the horizon shape entry closest to time.

    Parameters:
    time (float): Target time [M_sun].

    Returns:
    The coefficients.
    """
    if self.shape_times is None:
      self.load_shape_index()
    i = np.argmin(np.abs(self.shape_times - time))
    with open(self.shape_paths[self._shape_locs[0][i]], 'rb') as f:
      f.seek(self._shape_locs[1][i])
      return np.array(f.readline().split(), dtype=float)


  def draw_horizon(self, ax: plt.Axes, plane: str, time: float, scale: float = 1.0,
                   center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    """
    Draw the horizon shape on an axis object.

    Parameters:
    ax (plt.Axes): axis to draw on.
    plane   (str): which plane to draw.
    time  (float): time of the slice.
    scale (float): scale of the horizon.
    center (tuple): coordinate position of BH.

    Returns: None.
    """
    # Angle around BH and unit vectors (identity matrix and 
    # the row comes from the first/second letter of the specified 
    # plane). 
    psi = np.linspace(0.0, 2.0 * np.pi, 361)
    i1, i2 = 'xyz'.index(plane[0]), 'xyz'.index(plane[1])
    e1, e2 = np.eye(3)[i1], np.eye(3)[i2]
    
    # 3D unit direction and the radius along each direction.
    d = np.outer(np.cos(psi), e1) + np.outer(np.sin(psi), e2)
    r = HorizonFinder.shape_radius(self.shape_coeffs(time), np.arccos(d[:,2]),
                                  np.arctan2(d[:,1], d[:,0]))

    # Draw.
    c = np.asarray(center, dtype=float)
    ax.fill(scale * (c[i1] + r * np.cos(psi)), scale * (c[i2] + r * np.sin(psi)), color="black")


  @staticmethod
  def shape_radius(coeffs: np.ndarray, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """
    Apparent-horizon radius r(theta, phi) about the BH puncture (AthenaK fast-flow
    finder), from the real Y_lm expansion of the shape file.

    Parameters:
    coeffs (np.ndarray): Y_lm coefficients from shape_coeffs.
    theta (np.ndarray): Polar angle.
    phi (np.ndarray): Azimuthal angle.

    Returns:
    The horizon radius.
    """
    from scipy.special import sph_harm_y
    a = iter(coeffs)
    lmax = int(round(np.sqrt(coeffs.size))) - 1
    r = np.zeros(np.broadcast(theta, phi).shape)
    for l in range(lmax + 1):
      r += next(a) * sph_harm_y(l, 0, theta, phi).real
      for m in range(1, l + 1):
        Y = np.sqrt(2.0) * sph_harm_y(l, m, theta, phi)
        r += next(a) * Y.real + next(a) * Y.imag
    return r


  def horizon_radius(self, time: float, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """
    Apparent-horizon radius r(theta, phi) at the shape entry closest to time.

    Parameters:
    time (float): Target time [M_sun].
    theta (np.ndarray): Polar angle.
    phi (np.ndarray): Azimuthal angle.

    Returns:
    The horizon radius.
    """
    return self.shape_radius(self.shape_coeffs(time), theta, phi)

  
  def mass_history(self) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Black hole mass over time, valid rows only, sorted and unique in time.

    Returns:
    (time, mass) [Msun], or None without horizon data.
    """
    if self.horizon_data is None:
      return None
    t, m = self.horizon_data['time'], self.horizon_data['mass']
    keep = np.isfinite(m) & (m > 0)
    t, first = np.unique(t[keep], return_index=True)
    return t, m[keep][first]


  @mpl.rc_context(STYLE)
  def plot_horizon(self, output_path: Path,
                   merger_time: float | None = None, MBH: float = None,
                   CHIBH: float = None) -> None:
    """
    Simple function that plots irreducible mass, spin parameter, minimum radius, and area.

    Parameters:
    output_path (str): Path where to store the plot.
    merger_time (float): Time of merger [Msun].
    MBH         (float): BH mass in the initial data.
    CHIBH       (float): BH spin in the initial data.

    Returns:
    None.
    """
    if self.horizon_data is None:
      print(f"  {_style('$', _DIM)} Skipping horizon plot: no data!")
      return
    data = self.horizon_data
    if len(data) != HORIZON_NCOLS:
      print(f"  {_style('$', _DIM)} Skipping horizon plot: needs the {HORIZON_NCOLS}-column layout, found {len(data)} columns!")
      return
    ylabs = [r"$M_\mathrm{irr}$", r"$\chi$", r"$r_\mathrm{min}$", 
             r"$\log_{10}|\langle\Theta\rangle\,M_\mathrm{irr}|$"]
    thor = (data["time"] - (merger_time or 0.0)) * MSUN_TO_MS

    fig, ax = plt.subplots(4, 1, figsize=(6,10), sharex=True, layout="compressed")
    ax[0].plot(thor, data["mass_irr"],
                    color=COLORS[0])
    if MBH is not None:
      ax[0].axhline(MBH, color="grey", ls="dashed")
    ax[1].plot(thor, data["chi"],
                  color=COLORS[1])
    if CHIBH is not None:
      ax[1].axhline(CHIBH, color="grey", ls="dashed")
    ax[2].plot(thor, data["minradius"],
                    color=COLORS[2])

    # Area-weighted mean expansion.
    theta = data["hmean"] / data["area"] * data["mass_irr"]
    with np.errstate(divide="ignore"):
      logth = np.where(theta != 0.0, np.log10(np.abs(theta)), np.nan)
    ax[3].plot(thor, logth, color=COLORS[3])
    ax[3].axhline(0.0, color="grey", ls="dashed")
    ax[3].set_ylim(-9, -2)

    for a, yl in zip(ax, ylabs):
      a.set_xlim(np.min(thor), np.max(thor))
      a.set_ylabel(yl)

    xlabel = r"$t$ [ms]" if merger_time is None else r"$t - t_\mathrm{mrg}$ [ms]"
    ax[3].set_xlabel(xlabel)

    horizon_fig = output_path / f"{self.prefix}_horizon_{self.index}_data.png"
    plt.savefig(horizon_fig, dpi=150)
    plt.close(fig)
    print(f"  {_style('$', _DIM)} Wrote {_style(horizon_fig, _CYAN)}...")