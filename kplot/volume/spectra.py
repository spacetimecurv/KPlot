"""
Spectra analysis for a post-merger disk from an AthenaK BHNS 3D snapshot.

Needs the fields in FIELDS from 3D bin dumps of any output block (e.g. mhd_w_bcc).

Outputs (written to --outdir):
  spectra.h5   attrs target_dx, win_radius, and one group per snapshot, '<snapshot>', holding
                 attrs  time_code [Msun], time_ms [ms], center [Msun], complete
                 k      wavenumber [1/Msun] (Nk)
                 P_v, P_B, P_KE  isotropic power spectra of v, B and sqrt(rho) v (Nk)
  spectra.mp4  (plot step) one frame per snapshot

Reading the output:
  import h5py
  with h5py.File("spectra.h5", "r") as f:
    snaps = sorted(f, key=lambda s: f[s].attrs["time_code"])
    g = f[snaps[-1]]
    t = g.attrs["time_ms"]
    k, P_v, P_B = g["k"][:], g["P_v"][:], g["P_B"][:]
  Or, all snapshots sorted by time as dicts: kplot.volume.spectra._load(outdir).

Command line:
  kplot-volume-spectra --simpath DIR --outdir DIR --target-dx 0.25 [--win-radius 8]
    [--tracker FILE | --center X Y Z] [--plot]
  kplot-volume-spectra --outdir DIR --plot-only
"""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
import os
import shutil
import tempfile
import argparse
from pathlib import Path

# Third-party libraries.
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

# KPlot utility.
from kplot.system.tracker import Tracker
from kplot.utils.bin3d import block_cell_geometry, tracker_center
from kplot.utils.catalog import dump_dirs, find, scan
from kplot.utils.constants import MSUN_TO_MS
from kplot.utils.movie import make_movies
from kplot.utils.parallel import default_workers, pool_imap
from kplot.volume.cells import read_blocks
from kplot.utils.style import _style, _DIM, _BOLD, _CYAN


# =============================================================
# Fields.
# =============================================================
FIELDS = ('dens', 'velx', 'vely', 'velz', 'bcc1', 'bcc2', 'bcc3')
OUTPUT_FILE = 'spectra.h5'

# Per-worker state.
_W_TRACKER = None


# =============================================================
# Multiprocess worker.
# =============================================================
def _init_spectra_worker(tracker: dict | None) -> None:
  """
  Pool initializer: store the tracker data.

  Parameters:
  tracker (dict): Tracker data of one object, or None.

  Returns:
  None.
  """
  global _W_TRACKER
  _W_TRACKER = tracker


def _process_snapshot_spectra(args: tuple) -> dict:
  """
  Per-snapshot worker for the spectra analysis.

  Parameters:
  args (tuple): (snapshot, target_dx, window_rad, center).

  Returns:
  The spectra of the snapshot, written to spectra.h5 by analyze.
  """
  # Unpack arguments.
  (snap, target_dx, window_rad, center) = args

  # Read the data.
  snapshot = snap.tag
  data_mhd = read_blocks(snap)
  time     = data_mhd['time']
  x1, x2, x3, _, dx, _, _ = block_cell_geometry(data_mhd) # CC-coordinates and volume for each MB.

  # Get the center of the remnant (the box drifts with it).
  center = tracker_center(_W_TRACKER, time, center)

  # Primitives.
  rho = np.asarray(data_mhd['mb_data']['dens'])
  B1  = np.asarray(data_mhd['mb_data']['bcc1'])
  B2  = np.asarray(data_mhd['mb_data']['bcc2'])
  B3  = np.asarray(data_mhd['mb_data']['bcc3'])
  v1  = np.asarray(data_mhd['mb_data']['velx'])
  v2  = np.asarray(data_mhd['mb_data']['vely'])
  v3  = np.asarray(data_mhd['mb_data']['velz'])

  # MeshBlock statistics.
  NZ = int(np.shape(x3)[1])
  NY = int(np.shape(x2)[1])
  NX = int(np.shape(x1)[1])

  # Mask the blocks at the target resolution.
  mask = np.isclose(dx, target_dx)
  fine_mbs = np.flatnonzero(mask)
  minx, maxx = x1[mask,0].min(), x1[mask,NX-1].max()
  miny, maxy = x2[mask,0].min(), x2[mask,NY-1].max()
  minz, maxz = x3[mask,0].min(), x3[mask,NZ-1].max()

  # Fill the fine arrays.
  fine_points_x = int((maxx - minx) / target_dx) + 1
  fine_points_y = int((maxy - miny) / target_dx) + 1
  fine_points_z = int((maxz - minz) / target_dx) + 1
  finerho = np.zeros((fine_points_z, fine_points_y, fine_points_x))
  finevx  = np.zeros((fine_points_z, fine_points_y, fine_points_x))
  finevy  = np.zeros((fine_points_z, fine_points_y, fine_points_x))
  finevz  = np.zeros((fine_points_z, fine_points_y, fine_points_x))
  finebx  = np.zeros((fine_points_z, fine_points_y, fine_points_x))
  fineby  = np.zeros((fine_points_z, fine_points_y, fine_points_x))
  finebz  = np.zeros((fine_points_z, fine_points_y, fine_points_x))
  finex   = np.zeros(fine_points_x)
  finey   = np.zeros(fine_points_y)
  finez   = np.zeros(fine_points_z)

  for m in fine_mbs:
    zind = int((x3[m,0] - minz) / target_dx)
    yind = int((x2[m,0] - miny) / target_dx)
    xind = int((x1[m,0] - minx) / target_dx)
    finerho[zind:zind+NZ, yind:yind+NY, xind:xind+NX] = rho[m,:,:,:]
    finevx[zind:zind+NZ, yind:yind+NY, xind:xind+NX]  = v1[m,:,:,:]
    finevy[zind:zind+NZ, yind:yind+NY, xind:xind+NX]  = v2[m,:,:,:]
    finevz[zind:zind+NZ, yind:yind+NY, xind:xind+NX]  = v3[m,:,:,:]
    finebx[zind:zind+NZ, yind:yind+NY, xind:xind+NX]  = B1[m,:,:,:]
    fineby[zind:zind+NZ, yind:yind+NY, xind:xind+NX]  = B2[m,:,:,:]
    finebz[zind:zind+NZ, yind:yind+NY, xind:xind+NX]  = B3[m,:,:,:]
    finex[xind:xind+NX] = x1[m,:]
    finey[yind:yind+NY] = x2[m,:]
    finez[zind:zind+NZ] = x3[m,:]

  # Mask the points on the window radius (relative to the remnant center).
  r = np.sqrt((finex[None,None,:] - center[0])**2 +
              (finey[None,:,None] - center[1])**2 +
              (finez[:,None,None] - center[2])**2)
  finevx[r>window_rad] = finevx[r>window_rad] * np.exp(-(r[r>window_rad]))
  finevy[r>window_rad] = finevy[r>window_rad] * np.exp(-(r[r>window_rad]))
  finevz[r>window_rad] = finevz[r>window_rad] * np.exp(-(r[r>window_rad]))
  finebx[r>window_rad] = finebx[r>window_rad] * np.exp(-(r[r>window_rad]))
  fineby[r>window_rad] = fineby[r>window_rad] * np.exp(-(r[r>window_rad]))
  finebz[r>window_rad] = finebz[r>window_rad] * np.exp(-(r[r>window_rad]))

  finekex = np.sqrt(finerho) * finevx
  finekey = np.sqrt(finerho) * finevy
  finekez = np.sqrt(finerho) * finevz

  # Compute the N-dim. discrete Fourier transform
  # on the magnetic field components and the velocity.
  # Use B directly (not B/sqrt(rho)).
  ftbx  = np.fft.fftn(finebx)
  ftby  = np.fft.fftn(fineby)
  ftbz  = np.fft.fftn(finebz)
  ftvx  = np.fft.fftn(finevx)
  ftvy  = np.fft.fftn(finevy)
  ftvz  = np.fft.fftn(finevz)
  ftkex = np.fft.fftn(finekex)
  ftkey = np.fft.fftn(finekey)
  ftkez = np.fft.fftn(finekez)

  # Return the discrete Fourier transform sample
  # frequencies and shift the zero-frequency component
  # to the center of the spectrum. The fine grid isn't necessarily a cube
  # (the finest-level MeshBlocks don't have to span equal extents along
  # x/y/z), so each axis needs its own frequency array.
  ftkz  = np.fft.fftshift(np.fft.fftfreq(finebx.shape[0], d=target_dx))
  ftky  = np.fft.fftshift(np.fft.fftfreq(finebx.shape[1], d=target_dx))
  ftkx  = np.fft.fftshift(np.fft.fftfreq(finebx.shape[2], d=target_dx))
  ftbx  = np.fft.fftshift(ftbx)
  ftby  = np.fft.fftshift(ftby)
  ftbz  = np.fft.fftshift(ftbz)
  ftvx  = np.fft.fftshift(ftvx)
  ftvy  = np.fft.fftshift(ftvy)
  ftvz  = np.fft.fftshift(ftvz)
  ftkex = np.fft.fftshift(ftkex)
  ftkey = np.fft.fftshift(ftkey)
  ftkez = np.fft.fftshift(ftkez)

  # Normalize.
  ftbx  = ftbx / ftbx.size
  ftby  = ftby / ftby.size
  ftbz  = ftbz / ftbz.size
  ftvx  = ftvx / ftvx.size
  ftvy  = ftvy / ftvy.size
  ftvz  = ftvz / ftvz.size
  ftkex = ftkex / ftkex.size
  ftkey = ftkey / ftkey.size
  ftkez = ftkez / ftkez.size

  # Interpolate the FT of magnetic field and velocity onto
  # the sample grid. Grid axes match the array axis order (z, y, x).
  interpftbx  = RegularGridInterpolator((ftkz,ftky,ftkx), ftbx, method='linear')
  interpftby  = RegularGridInterpolator((ftkz,ftky,ftkx), ftby, method='linear')
  interpftbz  = RegularGridInterpolator((ftkz,ftky,ftkx), ftbz, method='linear')
  interpftvx  = RegularGridInterpolator((ftkz,ftky,ftkx), ftvx, method='linear')
  interpftvy  = RegularGridInterpolator((ftkz,ftky,ftkx), ftvy, method='linear')
  interpftvz  = RegularGridInterpolator((ftkz,ftky,ftkx), ftvz, method='linear')
  interpftkex = RegularGridInterpolator((ftkz,ftky,ftkx), ftkex, method='linear')
  interpftkey = RegularGridInterpolator((ftkz,ftky,ftkx), ftkey, method='linear')
  interpftkez = RegularGridInterpolator((ftkz,ftky,ftkx), ftkez, method='linear')

  # Create a spherical grid. Cap the sampled radius to the smallest of the
  # three axes' Nyquist limits, so the spherical samples below never fall
  # outside any interpolator's grid.
  maxrad = min(ftkx[-1], ftky[-1], ftkz[-1])
  nrad   = int(min(finebx.shape) / 2 + 1)
  ntheta = 30
  nphi = 60

  kr_mhd    = np.linspace(0, maxrad, nrad)
  ktheta    = np.linspace(0, np.pi, ntheta)
  kphi      = np.linspace(0, 2.0 * np.pi, nphi)
  sinktheta = np.sin(ktheta)
  cosktheta = np.cos(ktheta)
  sinkphi   = np.sin(kphi)
  coskphi   = np.cos(kphi)
  dktheta   = np.pi / ntheta
  dkphi     = 2.0 * np.pi / nphi

  powerb_mhd  = np.zeros(len(kr_mhd))
  powerv_mhd  = np.zeros(len(kr_mhd))
  powerke_mhd = np.zeros(len(kr_mhd))

  kz = np.zeros((nphi, ntheta, nrad))
  ky = np.zeros((nphi, ntheta, nrad))
  kx = np.zeros((nphi, ntheta, nrad))

  kx = kr_mhd[None,None,:] * sinktheta[None,:,None] * coskphi[:,None,None]
  ky = kr_mhd[None,None,:] * sinktheta[None,:,None] * sinkphi[:,None,None]
  kz = kr_mhd[None,None,:] * cosktheta[None,:,None]

  bxsph  = interpftbx((kz,ky,kx) )
  bysph  = interpftby((kz,ky,kx) )
  bzsph  = interpftbz((kz,ky,kx) )
  vxsph  = interpftvx((kz,ky,kx) )
  vysph  = interpftvy((kz,ky,kx) )
  vzsph  = interpftvz((kz,ky,kx) )
  kexsph = interpftkex((kz,ky,kx) )
  keysph = interpftkey((kz,ky,kx) )
  kezsph = interpftkez((kz,ky,kx) )

  powerb_mhd  = np.sum(np.sum((np.absolute(bxsph)**2 + np.absolute(bysph)**2 + np.absolute(bzsph)**2)
                              * dktheta * dkphi * sinktheta[None,:,None] * kr_mhd[None,None,:]**2, axis=0), axis=0)
  powerv_mhd  = np.sum(np.sum((np.absolute(vxsph)**2 + np.absolute(vysph)**2 + np.absolute(vzsph)**2)
                              * dktheta * dkphi * sinktheta[None,:,None] * kr_mhd[None,None,:]**2, axis=0), axis=0)
  powerke_mhd = np.sum(np.sum((np.absolute(kexsph)**2 + np.absolute(keysph)**2 + np.absolute(kezsph)**2)
                              * dktheta * dkphi * sinktheta[None,:,None] * kr_mhd[None,None,:]**2, axis=0), axis=0)

  del data_mhd # Free up memory.

  return {"snapshot": snapshot, "time": time, "center": np.asarray(center, dtype=float),
          "k": kr_mhd, "P_v": powerv_mhd, "P_B": powerb_mhd, "P_KE": powerke_mhd}


def _write_snapshot(path: Path, res: dict) -> None:
  """
  Write the spectra of one snapshot into its group of spectra.h5.

  Parameters:
  path (Path): Path to spectra.h5.
  res (dict): Outputs of _process_snapshot_spectra.

  Returns:
  None.
  """
  with h5py.File(path, "a") as f:
    if res["snapshot"] in f:
      del f[res["snapshot"]]
    g = f.create_group(res["snapshot"])
    g.attrs["time_code"] = res["time"]
    g.attrs["time_ms"]   = res["time"] * MSUN_TO_MS
    g.attrs["center"]    = res["center"]
    for k in ("k", "P_v", "P_B", "P_KE"):
      g[k] = res[k]
    g.attrs["complete"] = True


def analyze(simpath: str, outdir: str, target_dx: float, win_radius: float = 8.0,
            batchtools: bool = True, jobname: str | None = None,
            drop_first_bins: int | None = None, tracker: "str | Path | Tracker | None" = None,
            center: list | None = None, n_workers: int | None = None,
            overwrite: bool = False) -> None:
  """
  Run the spectra analysis over every snapshot under simpath and write <outdir>/spectra.h5.

  Parameters:
  simpath (str): Simulation directory holding the output-XXXX segments, or
                 (without batchtools) the directory of the 3D binary files.
  outdir (str): Output directory.
  target_dx (float): Target resolution on the finest MeshBlock.
  win_radius (float): Windowing radius.
  batchtools (bool): Whether simpath holds batchtools output-XXXX segments.
  jobname (str): Only use dumps named <jobname>.* (default: all).
  drop_first_bins (int): Drop snapshots whose counter is below this (inspiral).
  tracker (str | Tracker): Tracker file, or a loaded Tracker (object 0), used to center
                           the window on the remnant as it drifts across the domain.
  center (list): Fixed center of the remnant, used if no tracker is given.
  n_workers (int): Number of worker processes.
  overwrite (bool): Reprocess snapshots already in spectra.h5.

  Returns:
  None.
  """
  streams = scan(dump_dirs(simpath, "bin", batchtools), "bin", jobname)
  snaps = find(streams, FIELDS)
  if drop_first_bins is not None:
    snaps = [s for s in snaps if int(s.tag) >= drop_first_bins]
  if not snaps:
    raise RuntimeError("No complete spectra snapshot found!")

  os.makedirs(outdir, exist_ok=True)
  path = Path(outdir, OUTPUT_FILE)
  if not overwrite and path.is_file():
    with h5py.File(path, "r") as f:
      done = {k for k, g in f.items() if g.attrs.get("complete", False)}
    skipped = [s for s in snaps if s.tag in done]
    if skipped:
      print(f"  {_style('$', _DIM)} Skipping {_style(len(skipped), _BOLD)} snapshots already in {_style(path, _CYAN)} (--overwrite to redo)")
      snaps = [s for s in snaps if s.tag not in done]
    if not snaps:
      print(f"  {_style('$', _DIM)} Nothing left to do.")
      return

  if isinstance(tracker, (str, Path)):
    tracker = Tracker.from_file(tracker)
  tracker_data = (tracker.tracker_data or {}).get(0) if tracker is not None else None

  with h5py.File(path, "a") as f:
    f.attrs["target_dx"]  = target_dx
    f.attrs["win_radius"] = win_radius

  n_workers = n_workers or default_workers()
  worker_args = [(snap, target_dx, win_radius, center) for snap in snaps]
  print(f"  {_style('$', _DIM)} Processing {_style(len(worker_args), _BOLD)} snapshots with n_worker={_style(n_workers, _BOLD)}...")
  for res in pool_imap(_process_snapshot_spectra, worker_args, n_workers,
                       initializer=_init_spectra_worker, initargs=(tracker_data,),
                       progress=True):
    _write_snapshot(path, res)
  print(f"  {_style('$', _DIM)} All outputs saved to {_style(path, _CYAN)}")


# =============================================================
# Plotting.
# =============================================================
SPECTRUM_CURVES = [
    ("P_v", r"$P_v(k)$", "tab:blue"),
    ("P_B", r"$P_B(k)$", "tab:red"),
    ("P_KE", r"$P_{KE}(k)$", "tab:green"),
]

SPECTRUM_REFS = [
    ("P_v", -5.0 / 3.0, "Kolmogorov"),
    ("P_B", 3.0 / 2.0, "Kazantsev"),
]


def _load(outdir: str) -> list[dict]:
  """
  Every complete snapshot of spectra.h5, sorted by time.

  Parameters:
  outdir (str): Spectra analysis directory.

  Returns:
  list of {'snap', 'time', 'k', 'spectra': {'P_v', 'P_B', 'P_KE'}}.
  """
  path = Path(outdir, OUTPUT_FILE)
  if not path.is_file():
    return []
  out = []
  with h5py.File(path, "r") as f:
    for name, g in f.items():
      if not g.attrs.get("complete", False):
        continue
      out.append({"snap": name, "time": float(g.attrs["time_code"]), "k": g["k"][:],
                  "spectra": {key: g[key][:] for key, _, _ in SPECTRUM_CURVES}})
  return sorted(out, key=lambda d: d["time"])


def plot_spectrum(k: np.ndarray, spectra: dict[str, np.ndarray], snap: str, time: float,
                  outfile: str, xlim: tuple | None = None, ylim: tuple | None = None) -> None:
  """
  Plot the isotropic power spectra with Kolmogorov/Kazantsev reference slopes.

  Parameters:
  k (np.ndarray): Wavenumbers.
  spectra (dict): {'P_v', 'P_B', 'P_KE'} of one snapshot.
  snap (str): Snapshot id.
  time (float): Snapshot time.
  outfile (str): Output figure.
  xlim (tuple): Fixed x-limits, e.g. for a movie.
  ylim (tuple): Fixed y-limits, e.g. for a movie.

  Returns:
  None.
  """
  fig, ax = plt.subplots(figsize=(6, 5))
  for key, label, color in SPECTRUM_CURVES:
    ax.plot(k, spectra[key], color=color, label=label)

  # Reference slopes, anchored to the spectrum a third of the way into the
  # resolved k-range.
  for key, exponent, name in SPECTRUM_REFS:
    finite = (k > 0) & np.isfinite(spectra[key]) & (spectra[key] > 0)
    if finite.sum() < 4:
      continue
    kk, ss = k[finite], spectra[key][finite]
    i_ref = len(kk) // 3
    amp = ss[i_ref] / kk[i_ref]**exponent
    k_line = kk[[0, -1]]
    ax.plot(k_line, amp * k_line**exponent, ls="--", lw=1, color="gray",
            label=rf"{name} ($k^{{{exponent:+.2f}}}$)".replace("+", ""))

  ax.set_xscale("log")
  ax.set_yscale("log")
  ax.set_xlabel(r"$k$  [code units]")
  ax.set_ylabel(r"$P(k)$")
  ax.legend(fontsize=8, loc="upper right")
  ax.set_title(f"snapshot {snap}, t = {time:.2f} code units")
  if xlim is not None:
    ax.set_xlim(*xlim)
  if ylim is not None:
    ax.set_ylim(*ylim)

  fig.tight_layout()
  fig.savefig(outfile, dpi=150)
  plt.close(fig)


def plot(outdir: str, fps: int = 12, stride: int = 1) -> None:
  """
  Render a movie of the spectra, one frame per snapshot on fixed axes (frames deleted).

  Parameters:
  outdir (str): Spectra analysis directory; the movie goes there too.
  fps (int): Frames per second of the movie.
  stride (int): Use every stride-th snapshot.

  Returns:
  None.
  """
  data = _load(outdir)
  if not data:
    print(f"  {_style('$', _DIM)} No spectra output found; skipping.")
    return
  k_pos = np.concatenate([d["k"][d["k"] > 0] for d in data])
  xlim = (k_pos.min(), k_pos.max())
  lo, hi = [], []
  for key, _, _ in SPECTRUM_CURVES:
    P = np.concatenate([d["spectra"][key][(d["k"] > 0) & (d["spectra"][key] > 0)] for d in data])
    if P.size:
      lo.append(np.percentile(P, 1))
      hi.append(P.max())
  ylim = (0.3 * min(lo), 3.0 * max(hi))

  frames = Path(tempfile.mkdtemp(prefix=".frames_", dir=outdir))
  try:
    (frames / "spectra").mkdir()
    for n, d in enumerate(data):
      plot_spectrum(d["k"], d["spectra"], d["snap"], d["time"],
                    frames / "spectra" / f"spectra_{n:05d}.png", xlim=xlim, ylim=ylim)
    make_movies(frames, Path(outdir), prefix="", fps=fps, stride=stride, delete_frames=True)
  finally:
    shutil.rmtree(frames, ignore_errors=True)


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  Command-line entry point of the spectra analysis.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  None.
  """
  ap = argparse.ArgumentParser(
      description="Power spectra of the post-merger disk for AthenaK data.",
      formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  ap.add_argument("--simpath", "--bindir", dest="simpath", default=None,
                  help="Simulation directory holding the output-XXXX segments, "
                       "or (with --no-batchtools) the directory of the 3D bin files.")
  ap.add_argument("--batchtools", action=argparse.BooleanOptionalAction, default=True,
                  help="Search the 3D bin files in <simpath>/output-XXXX[/bin]; "
                       "--no-batchtools searches <simpath>[/bin] only.")
  ap.add_argument("--jobname", default=None,
                  help="Only use dumps named <jobname>.* [default: all].")
  ap.add_argument("--outdir", required=True,
                    help="Output directory path.")
  ap.add_argument("--drop-first-bins", default=None, type=int,
                    help="Drop snapshots whose counter is below this (inspiral).")
  ap.add_argument("--target-dx", default=None, type=float,
                  help="Resolution on the finest MeshBlock.")
  ap.add_argument("--win-radius", type=float, default=8.0,
                  help="Windowing radius.")
  ap.add_argument("--tracker", default=None,
                  help="Path to the tracker file used to center the window on the remnant.")
  ap.add_argument("--center", type=float, nargs=3, default=None,
                  metavar=("X", "Y", "Z"),
                  help="Fixed center of the remnant, used if no tracker is given.")
  ap.add_argument("--n-workers", type=int, default=None,
                  help="Worker processes for the snapshot loop. "
                        "Default: min(8, cpu_count()).")
  ap.add_argument("--overwrite", action="store_true",
                  help="Reprocess snapshots already in <outdir>/spectra.h5. "
                       "By default they are skipped.")
  ap.add_argument("--plot", action="store_true", help="Render the movie after the analysis.")
  ap.add_argument("--plot-only", action="store_true",
                  help="Skip the analysis and render the movie of the existing spectra.h5.")
  ap.add_argument("--fps", type=int, default=12, help="Frames per second of the movie.")
  ap.add_argument("--stride", type=int, default=1, help="Use every stride-th snapshot.")
  args = ap.parse_args(argv)

  if not args.plot_only:
    if args.simpath is None or args.target_dx is None:
      ap.error("--simpath and --target-dx are required unless --plot-only is given!")
    analyze(args.simpath, args.outdir, args.target_dx, win_radius=args.win_radius,
            batchtools=args.batchtools, jobname=args.jobname,
            drop_first_bins=args.drop_first_bins, tracker=args.tracker, center=args.center,
            n_workers=args.n_workers, overwrite=args.overwrite)
  if args.plot or args.plot_only:
    plot(args.outdir, fps=args.fps, stride=args.stride)


if __name__ == "__main__":
  main()
