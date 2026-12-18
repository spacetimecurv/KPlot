"""
Poynting-flux analysis on an AthenaK spherical extraction surface.

Each snapshot's VTK files are loaded once and all shared intermediate
quantities (W, u_t, u^r, magnetic field in the fluid frame) are computed once.

Outputs (written to --output-dir):
  poynting_timeseries.txt     time [Msun], L_poynt [erg/s] (outgoing positive)
  poynting_map.h5             time [Msun], theta [rad], phi [rad],
                              dLdOmega [erg/s/sr] (Nt x Nphi x Ntheta)
  sphere_center_poynting.txt  time, xc, yc, zc [Msun]
  poynting.png                Poynting luminosity
  poynting_sphere.mp4         dL/dOmega on the upper and lower hemisphere

Command line:
    kplot-sphere-poynting --sph-dir DIR [--sph-dir DIR ...] \
        --output-dir DIR --radius 300 [--t-merger T]
"""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
import os
from pathlib import Path

# Third-party libraries.
import h5py
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm

# KPlot utility.
from kplot.utils.cli import sphere_parser
from kplot.utils.grmhd import fluid, sqrt_det
from kplot.utils.movie import make_movies
from kplot.utils.plotting import STYLE, COLORS, time_axis, savefig
from kplot.utils.surface import Surface, run, save_centers, stack
from kplot.utils.style import _style, _DIM, _CYAN
from kplot.utils.constants import CODE_POWER_CGS


# =============================================================
# Defaults.
# =============================================================
DEFAULT_RADIUS = 300.0
DEFAULT_JOBNAME = "bns"
CMAP = LinearSegmentedColormap.from_list('poynt', [
  (0.00, '#22e1f0'), (0.15, '#1f4fd8'), (0.40, '#9dc3e6'), (0.48, '#ffffff'), 
  (0.52, '#ffffff'), (0.60, '#e6a0a0'), (0.85, '#cc0000'), (0.95, '#ff8c00'),
  (1.00, '#ffd21e')
])


# =============================================================
# Compute.
# =============================================================
def _compute(s: Surface, ctx: None) -> dict:
  """
  Poynting luminosity dL/dOmega on the surface and its integral.

  Parameters:
  s (Surface): Extraction surface of one snapshot.
  ctx (None): Unused.

  Returns:
  {'poynt_flux', 'poynt_map', 'theta', 'phi'}.
  """
  f = fluid(s.metric, s.alpha, s.beta, s.vel, s.bcc)
  # dL/dOmega (adapted from plot-tools).
  poynt_map = -((f['b2'] * s.radial(f['u_up']) * f['u_t'] - s.radial(f['b_up']) * f['b_t'])
               * s.alpha * sqrt_det(s.metric) * s.radius**2) * CODE_POWER_CGS
  return {'poynt_flux': (poynt_map * s.dA).sum() / s.radius**2, 'poynt_map': poynt_map,
          'theta': s.theta_1d, 'phi': s.phi_1d}


# =============================================================
# Analyze.
# =============================================================
def analyze(sph_dirs: list[str], output_dir: str, radius: float = DEFAULT_RADIUS,
            jobname: str = DEFAULT_JOBNAME, n_workers: int | None = None) -> None:
  """
  Run the Poynting-flux analysis over every snapshot found in sph_dirs.

  Parameters:
  sph_dirs (list[str]): AthenaK output-XXXX/sph directories (all treated as one run).
  output_dir (str): Directory the outputs are written to.
  radius (float): SPH extraction radius [M_sun]; must have mhd_w_bcc/adm/z4c output.
  jobname (str): AthenaK job name prefixing the VTK files.
  n_workers (int): Worker processes for the snapshot loop (default: min(8, cpu_count())).

  Returns:
  None.
  """
  res = run(sph_dirs, jobname, radius, _compute, n_workers=n_workers)[float(radius)]
  time_arr       = stack(res, 'time')
  poynt_flux_arr = stack(res, 'poynt_flux')

  os.makedirs(output_dir, exist_ok=True)
  save_centers(Path(output_dir, 'sphere_center_poynting.txt'), res)
  print(f'  {_style("$", _DIM)} Peak Poynting luminosity: {poynt_flux_arr.max():.6e} (erg/s)')

  np.savetxt(Path(output_dir, 'poynting_timeseries.txt'),
             np.column_stack((time_arr, poynt_flux_arr)), header='time L_poynt', fmt='%.6e')
  with h5py.File(Path(output_dir, 'poynting_map.h5'), 'w') as f:
    f['time']     = time_arr
    f['theta']    = res[0]['theta']
    f['phi']      = res[0]['phi']
    f['dLdOmega'] = stack(res, 'poynt_map')

  print(f'  {_style("$", _DIM)} All outputs saved to {_style(output_dir, _CYAN)}')


# =============================================================
# Plotting.
# =============================================================
@mpl.rc_context(STYLE)
def plot(output_dir: str, radius: float, t_merger: float | None = None, stride: int = 1,
         movie: bool = True) -> None:
  """
  Plot the Poynting luminosity and a movie of dL/dOmega on the upper and lower hemisphere.

  Parameters:
  output_dir (str): Directory of analyze() outputs.
  radius   (float): SPH extraction radius [Msun].
  t_merger (float): Merger time [Msun].
  stride     (int): Use every stride-th snapshot for the movie.
  movie     (bool): Render the dL/dOmega movie.

  Returns:
  None.
  """
  t_ms, t_label = time_axis(t_merger)
  t_name = t_label.removesuffix(' [ms]')
  d = np.genfromtxt(Path(output_dir, 'poynting_timeseries.txt'), names=True)
  t = t_ms(d['time'])
  fig, ax = plt.subplots(figsize=(8, 4))
  ax.plot(t, d['L_poynt'], color=COLORS[2])
  ax.set_ylim(1e-6 * d['L_poynt'].max(), 3 * d['L_poynt'].max())
  ax.set(yscale='log', xlabel=t_label, ylabel=r'$L_\mathrm{EM}$ [erg s$^{-1}$]', xlim=(t[0], t[-1]),
         title=rf'$R = {radius:g}\,M_\odot$')
  savefig(fig, Path(output_dir, 'poynting.png'))

  if not movie:
    return
  frames = Path(output_dir, 'frames', 'sphere')
  frames.mkdir(parents=True, exist_ok=True)
  with h5py.File(Path(output_dir, 'poynting_map.h5'), 'r') as f:
    t, theta, phi, L = t_ms(f['time'][:]), np.degrees(f['theta'][:]), f['phi'][:], f['dLdOmega']
    idx = range(0, len(t), stride)
    vmax = max(np.abs(L[i]).max() for i in idx)
    norm = SymLogNorm(vmax * 1e-4, vmin=-vmax, vmax=vmax)
    top = int(np.log10(vmax))
    ticks = [s * 10.0**e for s in (-1, 1) for e in range(top - 2, top + 1)] + [0]
    north = theta <= 90
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), subplot_kw={'projection': 'polar'},
                             layout='constrained')
    meshes = []
    for ax, sel, r, rings in zip(axes, (north, ~north), (theta, 180 - theta),
                                 ((20, 40, 60, 80), (160, 140, 120, 100))):
      mesh = ax.pcolormesh(phi, r[sel], L[0][:, sel].T, cmap=CMAP, norm=norm, shading='nearest')
      meshes.append((mesh, sel))
      ax.set_rgrids((20, 40, 60, 80), [''] * 4)
      for g, label in zip((20, 40, 60, 80), rings):
        ax.text(np.radians(30), g - 6, rf'${label}^{{\circ}}$', ha='center', va='center', fontsize=13)
      ax.set_thetagrids((0, 90, 180, 270), [rf'${a}^{{\circ}}$' for a in (0, 90, 180, 270)], fontsize=13)
      ax.set_rlim(0, 90)
      ax.grid(ls=':', color='k', lw=0.6)
      ax.tick_params(which='both', direction='out')
      ax.minorticks_off()
    axes[0].set_title('upper hemisphere', fontsize=14)
    axes[1].set_title('lower hemisphere', fontsize=14)
    cb = fig.colorbar(mesh, ax=axes, ticks=ticks, pad=0.02, shrink=0.85,
                      label=r'$dL_\mathrm{EM}/d\Omega$ [erg s$^{-1}$ sr$^{-1}$]')
    cb.minorticks_off()
    title = fig.suptitle(' ')
    fig.canvas.draw()
    fig.set_layout_engine('none')
    for n, i in enumerate(idx):
      for mesh, sel in meshes:
        mesh.set_array(L[i][:, sel].T)
      title.set_text(rf'$R = {radius:g}\,M_\odot$, {t_name} = {t[i]:.2f} ms')
      fig.savefig(frames / f'poynting_sphere_{n:05d}.png', dpi=100)
    plt.close(fig)
  make_movies(Path(output_dir, 'frames'), Path(output_dir), prefix='poynting', delete_frames=True)


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  Command-line entry point of the Poynting-flux analysis.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  None.
  """
  p = sphere_parser(__doc__, radius=DEFAULT_RADIUS)
  p.add_argument("--t-merger", type=float, default=None, help="Merger time [Msun].")
  args = p.parse_args(argv)
  analyze(args.sph_dirs, args.output_dir, radius=args.radius,
          jobname=args.jobname, n_workers=args.n_workers)
  plot(args.output_dir, args.radius, args.t_merger)


if __name__ == '__main__':
  main()
