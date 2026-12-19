"""
Poynting-flux analysis on AthenaK spherical extraction surfaces.

Each snapshot's VTK files are loaded once and all shared intermediate
quantities (W, u_t, u^r, magnetic field in the fluid frame) are computed once.

Outputs (written to --output-dir):
  poynting.h5          one group per requested radius, 'r<radius>', holding
                         attrs     radius (stored surface), radius_requested [Msun]
                         time      [Msun] (Nt)
                         center    sphere center xc, yc, zc [Msun] (Nt x 3)
                         L_poynt   Poynting luminosity [erg/s] (Nt; outgoing positive)
                         theta     [rad] (Ntheta)
                         phi       [rad] (Nphi)
                         dLdOmega  [attrs scale erg/s/sr] (Nt x Nphi x Ntheta; float32, gzip,
                                   one chunk per snapshot)
  poynting.png         Poynting luminosity, all radii
  poynting_sphere.mp4  dL/dOmega on the upper and lower hemisphere, one row per radius

Reading the output:
    import h5py
    with h5py.File("poynting.h5", "r") as f:
        print(list(f))                       # ['r300', 'r400']
        g = f["r300"]
        t, L = g["time"][:], g["L_poynt"][:]
        theta, phi = g["theta"][:], g["phi"][:]
        L_map = g["dLdOmega"]
        frame = L_map[-1] * L_map.attrs["scale"]   # one snapshot [erg/s/sr] (Nphi, Ntheta)

Command line:
    kplot-sphere-poynting --sph-dir DIR [--sph-dir DIR ...] \
        --output-dir DIR --radius 300 [--radius 400 ...] [--t-merger T]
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
from kplot.utils.surface import MHD_FIELDS, Surface, nearest_radii, run, stack
from kplot.utils.style import _style, _BOLD, _DIM, _CYAN
from kplot.utils.constants import CODE_POWER_CGS


# =============================================================
# Defaults.
# =============================================================
DEFAULT_RADII = (300.0,)
DEFAULT_JOBNAME = "bns"
OUTPUT_FILE = 'poynting.h5'
MAP_SCALE = 1.0e45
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
  return {'poynt_flux': (poynt_map * s.dA).sum() / s.radius**2,
          'poynt_map': (poynt_map / MAP_SCALE).astype(np.float32), 'theta': s.theta_1d, 'phi': s.phi_1d}


# =============================================================
# Analyze.
# =============================================================
def analyze(sph_dirs: list[str], output_dir: str, radii: float | list = DEFAULT_RADII,
            jobname: str = DEFAULT_JOBNAME, n_workers: int | None = None,
            rel_tol: float = 0.05) -> None:
  """
  Run the Poynting-flux analysis over every snapshot found in sph_dirs.

  Parameters:
  sph_dirs (list[str]): AthenaK output-XXXX/sph directories (all treated as one run).
  output_dir (str): Directory the outputs are written to.
  radii (float | list): SPH extraction radii [M_sun]; need mhd_w_bcc/adm/z4c output.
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
      results = res.pop(r)
      if not results:
        print(f"  {_style('$', _DIM)} r = {r:g}: no snapshots; skipping.")
        continue
      L = stack(results, 'poynt_flux')
      g = f.create_group(f'r{r_req:g}')
      g.attrs['radius'] = r
      g.attrs['radius_requested'] = r_req
      g['time']    = stack(results, 'time')
      g['center']  = stack(results, 'center')
      g['L_poynt'] = L
      g['theta']   = results[0]['theta']
      g['phi']     = results[0]['phi']
      shape = results[0]['poynt_map'].shape
      ds = g.create_dataset('dLdOmega', shape=(len(results), *shape), dtype='f4',
                            chunks=(1, *shape), compression='gzip', compression_opts=4)
      ds.attrs['scale'] = MAP_SCALE
      ds.attrs['unit'] = 'erg/s/sr'
      for i, x in enumerate(results):
        ds[i] = x['poynt_map']
      print(f"  {_style('$', _DIM)} r = {r:g}: {_style(len(results), _BOLD)} snapshots, "
            f"peak Poynting luminosity {L.max():.6e} erg/s")

  print(f'  {_style("$", _DIM)} All outputs saved to {_style(output_dir, _CYAN)}')


# =============================================================
# Plotting.
# =============================================================
@mpl.rc_context(STYLE)
def plot(output_dir: str, t_merger: float | None = None, stride: int = 1,
         movie: bool = True) -> None:
  """
  Plot the Poynting luminosity of all radii and a movie of dL/dOmega on the upper and
  lower hemisphere, one row per radius.

  Parameters:
  output_dir (str): Directory of analyze() outputs.
  t_merger (float): Merger time [Msun].
  stride     (int): Use every stride-th snapshot for the movie.
  movie     (bool): Render the dL/dOmega movie.

  Returns:
  None.
  """
  path = Path(output_dir, OUTPUT_FILE)
  if not path.is_file():
    print(f"  {_style('$', _DIM)} No Poynting output found; skipping.")
    return
  t_ms, t_label = time_axis(t_merger)
  t_name = t_label.removesuffix(' [ms]')

  with h5py.File(path, 'r') as f:
    groups = sorted(f.values(), key=lambda g: g.attrs['radius'])
    radii  = [float(g.attrs['radius_requested']) for g in groups]

    fig, ax = plt.subplots(figsize=(8, 4))
    L_max = max(g['L_poynt'][:].max() for g in groups)
    for i, (g, r) in enumerate(zip(groups, radii)):
      ax.plot(t_ms(g['time'][:]), g['L_poynt'][:], color=COLORS[(i + 2) % len(COLORS)],
              label=rf'$R = {r:g}\,M_\odot$')
    t = t_ms(groups[0]['time'][:])
    ax.set_ylim(1e-6 * L_max, 3 * L_max)
    ax.set(yscale='log', xlabel=t_label, ylabel=r'$L_\mathrm{EM}$ [erg s$^{-1}$]',
           xlim=(t[0], t[-1]))
    if len(groups) > 1:
      ax.legend(frameon=False)
    savefig(fig, Path(output_dir, 'poynting.png'))

    if movie:
      _render_movie(groups, radii, t_ms, t_name, stride, Path(output_dir, 'frames', 'sphere'))
  if movie:
    make_movies(Path(output_dir, 'frames'), Path(output_dir), prefix='poynting',
                delete_frames=True)


def _render_movie(groups: list, radii: list, t_ms, t_name: str, stride: int,
                  frames: Path) -> None:
  """
  Frames of dL/dOmega on the upper and lower hemisphere, one row per radius.

  Parameters:
  groups (list): Radius groups of poynting.h5, sorted by radius.
  radii (list): Requested radii [Msun].
  t_ms (Callable): Time [Msun] -> plot time [ms].
  t_name (str): Name of the time axis.
  stride (int): Use every stride-th snapshot of the first radius.
  frames (Path): Frame folder.

  Returns:
  None.
  """
  frames.mkdir(parents=True, exist_ok=True)
  t = t_ms(groups[0]['time'][:])
  idx = list(range(0, len(t), stride))
  times = [t_ms(g['time'][:]) for g in groups]
  pick = [[int(np.argmin(np.abs(tg - t[i]))) for i in idx] for tg in times]

  fig, axes = plt.subplots(len(groups), 2, figsize=(13, 6 * len(groups)),
                           subplot_kw={'projection': 'polar'}, layout='constrained',
                           squeeze=False)
  rows = []
  for row, g, r, sel_idx in zip(axes, groups, radii, pick):
    theta, phi, L = np.degrees(g['theta'][:]), g['phi'][:], g['dLdOmega']
    scale = L.attrs['scale']
    vmax = scale * max(np.abs(L[i]).max() for i in sorted(set(sel_idx)))
    norm = SymLogNorm(vmax * 1e-4, vmin=-vmax, vmax=vmax)
    top = int(np.log10(vmax))
    ticks = [s * 10.0**e for s in (-1, 1) for e in range(top - 2, top + 1)] + [0]
    north = theta <= 90
    meshes = []
    for ax, sel, rr, rings, side in zip(row, (north, ~north), (theta, 180 - theta),
                                        ((20, 40, 60, 80), (160, 140, 120, 100)),
                                        ('upper', 'lower')):
      mesh = ax.pcolormesh(phi, rr[sel], scale * L[sel_idx[0]][:, sel].T, cmap=CMAP, norm=norm,
                           shading='nearest')
      meshes.append((mesh, sel))
      ax.set_rgrids((20, 40, 60, 80), [''] * 4)
      for gr, label in zip((20, 40, 60, 80), rings):
        ax.text(np.radians(30), gr - 6, rf'${label}^{{\circ}}$', ha='center', va='center',
                fontsize=13)
      ax.set_thetagrids((0, 90, 180, 270), [rf'${a}^{{\circ}}$' for a in (0, 90, 180, 270)],
                        fontsize=13)
      ax.set_rlim(0, 90)
      ax.grid(ls=':', color='k', lw=0.6)
      ax.tick_params(which='both', direction='out')
      ax.minorticks_off()
      ax.set_title(rf'$R = {r:g}\,M_\odot$, {side} hemisphere', fontsize=14)
    cb = fig.colorbar(mesh, ax=row, ticks=ticks, pad=0.02, shrink=0.85,
                      label=r'$dL_\mathrm{EM}/d\Omega$ [erg s$^{-1}$ sr$^{-1}$]')
    cb.minorticks_off()
    rows.append((L, scale, meshes, sel_idx))

  title = fig.suptitle(' ')
  fig.canvas.draw()
  fig.set_layout_engine('none')
  for n, i in enumerate(idx):
    for L, scale, meshes, sel_idx in rows:
      frame = scale * L[sel_idx[n]]
      for mesh, sel in meshes:
        mesh.set_array(frame[:, sel].T)
    title.set_text(rf'{t_name} = {t[i]:.2f} ms')
    fig.savefig(frames / f'poynting_sphere_{n:05d}.png', dpi=100)
  plt.close(fig)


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
  p = sphere_parser(__doc__, radii=list(DEFAULT_RADII))
  p.add_argument("--t-merger", type=float, default=None, help="Merger time [Msun].")
  args = p.parse_args(argv)
  radii = args.radii or list(DEFAULT_RADII)
  analyze(args.sph_dirs, args.output_dir, radii=radii,
          jobname=args.jobname, n_workers=args.n_workers)
  plot(args.output_dir, args.t_merger)


if __name__ == '__main__':
  main()
