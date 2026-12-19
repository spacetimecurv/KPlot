"""
Butterfly diagram analysis on an AthenaK spherical extraction surface.

Density-weighted, azimuthally-averaged toroidal (comoving b^phi) magnetic
field as a function of theta and time, revealing dynamo-driven polarity
reversals (cf. arXiv:2211.07158).

Outputs (written to --output-dir):
  butterfly.h5                     one group per requested radius, 'r<radius>', holding
                                    attrs  radius (stored surface), radius_requested [Msun]
                                    time   [Msun] (Nt)
                                    theta  [rad]  (Ntheta)
                                    bphi   density-weighted <b^phi> [code units] (Nt x Ntheta)
                                    center sphere center xc, yc, zc [Msun] (Nt x 3)
  butterfly.png                    stacked butterfly diagrams, one panel per radius

Reading the output:
  import h5py
  with h5py.File("butterfly.h5", "r") as f:
    print(list(f))                       # ['r25', 'r50', ...]
    g = f["r50"]
    r = g.attrs["radius"]                # stored surface radius [Msun]
    t, theta = g["time"][:], g["theta"][:]
    bphi = g["bphi"][:]                  # (Nt, Ntheta)

Command line:
    kplot-sphere-butterfly --sph-dir DIR [--sph-dir DIR ...] \
        --output-dir DIR --radius 50 [--plot] [--t-merger T]
    kplot-sphere-butterfly --output-dir DIR --radius 50 --plot-only [--t-merger T]
"""

# =============================================================
# Modules.
# =============================================================
# Built-on libraries.
import os
from collections import Counter
from pathlib import Path

# Third-party libraries.
import h5py
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

# KPlot utility.
from kplot.utils.cli import require_sph, sphere_parser
from kplot.utils.grmhd import fluid
from kplot.utils.plotting import savefig, time_axis, STYLE
from kplot.utils.quadrature import integrate_over_phi_riemann
from kplot.utils.surface import MHD_FIELDS, Surface, nearest_radii, run, stack
from kplot.utils.style import _style, _DIM, _CYAN, _BOLD


# =============================================================
# Defaults.
# =============================================================
DEFAULT_RADII = (50.0,)
DEFAULT_JOBNAME = "bns"
OUTPUT_FILE = "butterfly.h5"


# =============================================================
# Compute helper.
# =============================================================
def _compute(s: Surface, ctx: None) -> dict:
  """
  Density-weighted, azimuthally averaged toroidal field <b^phi>(theta).

  Parameters:
  s (Surface): Extraction surface of one snapshot.
  ctx (None): Unused.

  Returns:
  {'bphi_theta', 'theta'}.
  """
  f = fluid(s.metric, s.alpha, s.beta, s.vel, s.bcc)
  dens = s['dens']
  num = integrate_over_phi_riemann(s.azimuthal(f['b_up']) * dens, s.theta_1d, s.phi_1d)
  den = integrate_over_phi_riemann(dens, s.theta_1d, s.phi_1d)
  with np.errstate(divide='ignore', invalid='ignore'):
    bphi = np.where(den > 0, num / den, 0.0)
  return {'bphi_theta': bphi, 'theta': s.theta_1d}


def _common_grid(res: list, radius: float) -> list:
  """
  Keep snapshots on most common theta grid.

  Parameters:
  res     (list): result dicts of one radius, sorted by time.
  radius (float): radius of the results [Msun].

  Returns:
  list of the result dicts on the common grid.
  """
  key = lambda d: (len(d['theta']), round(float(d['theta'][0]), 6))
  grid, _ = Counter(key(d) for d in res).most_common(1)[0]
  kept = [d for d in res if key(d) == grid]
  if len(kept) < len(res):
    print(f"  {_style('$', _DIM)} r = {radius:g}: dropped {len(res) - len(kept)} snapshots "
          "on a different theta grid.")
  return kept


# =============================================================
# Analyze.
# =============================================================
def analyze(sph_dirs: list[str], output_dir: str, radii: float | list =  DEFAULT_RADII,
            jobname: str = DEFAULT_JOBNAME, n_workers: int | None = None,
            rel_tol: float = 0.05) -> None:
  """
  Run the butterfly diagram analysis over every snapshot found in sph_dirs.

  Parameters:
  sph_dirs (list[str]): AthenaK output-XXXX/sph directories (all treated as one run).
  output_dir (str): Directory the outputs are written to.
  radii (float | list): SPH extraction radii [M_sun].
  jobname (str): AthenaK job name prefixing the VTK files.
  n_workers (int): Worker processes for the snapshot loop (default: min(8, cpu_count())).
  rel_tol (float): Largest relative difference to the nearest stored surface.

  Returns:
  None.
  """
  stored = nearest_radii(sph_dirs, jobname, radii, MHD_FIELDS, rel_tol)
  res = run(sph_dirs, jobname, list(stored.values()), _compute, n_workers=n_workers)

  os.makedirs(output_dir, exist_ok=True)
  with h5py.File(Path(output_dir, OUTPUT_FILE), 'w') as f:
    for r_req, r in stored.items():
      if not res[r]:
        print(f"  {_style('$', _DIM)} r = {r:g}: no snapshots; skipping.")
        continue
      out  = _common_grid(res[r], r)
      bphi = stack(out, 'bphi_theta') # (Nt, Ntheta)
      g = f.create_group(f'r{r_req:g}')
      g.attrs['radius'] = r 
      g.attrs['radius_requested'] = r_req
      g['time']   = stack(out, 'time')
      g['theta']  = out[0]['theta']
      g['bphi']   = bphi
      g['center'] = stack(out, 'center')
      print(f"  {_style('$', _DIM)} r = {r:g}: {_style(len(out), _BOLD)} snapshots, peak |<b^phi>| = "
            f"{np.abs(bphi).max():.6e} (code units)")
    
  print(f'  {_style("$", _DIM)} All outputs saved to {_style(output_dir, _CYAN)}')


# =============================================================
# Plotting.
# =============================================================
@mpl.rc_context(STYLE)
def plot(output_dir: str, t_merger: float | None = None) -> None:
  """
  Butterfly diagram: density-weighted <b^phi>(theta, t), cf. Hayashi et al.
  (arXiv:2211.07158). Stacked panels, one per radius.

  Parameters:
  output_dir (str): Directory holding the analysis outputs; the figure goes there too.
  t_merger (float): Merger time [M_sun]; the time axis is then t - t_merger [ms].

  Returns:
  None.
  """
  path = Path(output_dir, OUTPUT_FILE)
  if not path.is_file():
    print(f"  {_style('$', _DIM)} No butterfly diagram output found; skipping.")
    return

  with h5py.File(path, 'r') as f:
    data = sorted(({'radius': g.attrs['radius'], 'time': g['time'][:],
                    'theta': g['theta'][:], 'bphi': g['bphi'][:]} for g in f.values()),
                    key=lambda d: d["radius"])
  data = [d for d in data if np.abs(d['bphi']).max() > 0]
  if not data:
    print(f"  {_style('$', _DIM)} Butterfly diagrams all zero; skipping.")
    return

  t_ms, xlabel = time_axis(t_merger)
  fig, axes = plt.subplots(len(data), 1, figsize=(10, 3.5 * len(data)), sharex=True,
                           squeeze=False)
  for ax, d in zip(axes[:,0], data):
    vmax = np.abs(d['bphi']).max()
    norm = SymLogNorm(linthresh=vmax / 1e3, vmin=-vmax, vmax=vmax, base=10)
    mesh = ax.pcolormesh(t_ms(d['time']), d['theta'], d['bphi'].T, cmap='RdBu_r', 
                         norm=norm, shading='nearest', rasterized=True)
    ax.set_ylabel(r'$\theta$')
    ax.set_ylim(0.0, np.pi)
    ax.set_yticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
    ax.set_yticklabels([r'$0$', r'$\pi/4$', r'$\pi/2$', r'$3\pi/4$', r'$\pi$'])
    ax.text(0.01, 0.94, rf'$R = {d["radius"]:.4g}\,M_\odot$', transform=ax.transAxes,
            ha='left', va='top', fontsize=14,
            bbox=dict(boxstyle='round', fc='white', ec='none', alpha=0.8))
    top = int(np.floor(np.log10(vmax)))
    cbar = fig.colorbar(mesh, ax=ax, pad=0.01, 
                        ticks=[-10.0**top, -10.0**(top - 2), 0, 10.0**(top - 2), 10.0**top])
    cbar.set_label(r'$\langle b^\phi \rangle$')
    cbar.ax.minorticks_off()
  axes[-1,0].set_xlabel(xlabel)
  savefig(fig, Path(output_dir, 'butterfly.png'))


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  Command-line entry point of the butterfly analysis.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  None.
  """
  p = sphere_parser(__doc__, radii=list(DEFAULT_RADII), plot=True)
  args = p.parse_args(argv)
  require_sph(p, args)
  if not args.plot_only:
    analyze(args.sph_dirs, args.output_dir, radii=args.radii or list(DEFAULT_RADII),
            jobname=args.jobname, n_workers=args.n_workers)
  if args.plot or args.plot_only:
    plot(args.output_dir, t_merger=args.t_merger)


if __name__ == '__main__':
  main()
