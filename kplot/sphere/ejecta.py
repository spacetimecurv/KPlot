"""
Ejecta analysis on an AthenaK spherical extraction surface.

Unbound matter is selected with the geodesic (geo: u_t < -1) and the Bernoulli
(Ber: h*u_t < -h_min) criteria.

Outputs (written to --output-dir):
  ejecta_scalars.txt     name | geo | Ber | unit, accumulated up to t_stop
  ejecta_timeseries.txt  one row per snapshot (whole run), read with
                         np.genfromtxt(file, names=True):
                          Mdot_<crit>, Mdot_fast_<crit> ejection rates [Msun/Msun]
                          <average>_now_<crit>          averages of the current outflow
                          <scalar>_<crit>               scalars accumulated up to this time
  sphere_center_ejecta.txt  time, xc, yc, zc [Msun]
  ejecta_histograms.h5   mass per bin [Msun] up to t_stop, one group per quantitiy of BINS:
                          <quantity>/edges              bin edges
                          <quantity>/<crit>             mass per bin
                          <quantity>/<crit>_theta       mass per bin and theta bin
                          <quantity>/<crit>_rate        ejection rate per snapshot and bin
                          <quantity>/<crit>_theta_rate  same with theta (--per_iteration_out)
                          theta/edges, <crit>, <crit>_rate
                          time                          snapshot times of the rates
                        Values outside of the bins are counted in the first/last bin.

Command line:
  kplot-sphere-ejecta --sph-dir DIR [--sph-dir DIR ...] --eos-table TABLE.h5 \
    --output-dir DIR --radius 300 [--t-merger T --t-post-ms 25] \
    [--per_iteration_out True]
"""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
import os
from pathlib import Path
import h5py

# Third-party libraries.
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.integrate import cumulative_trapezoid

# KPlot utility.
from kplot.utils.cli import bool_arg, sphere_parser
from kplot.utils.constants import B_UNIT, CLIGHT_CGS, MSUN_CGS, MSUN_TO_MS, P_UNIT
from kplot.utils.eos import enthalpy, entropy, load_eos
from kplot.utils.grmhd import fluid, sqrt_det
from kplot.utils.movie import make_movies
from kplot.utils.plotting import STYLE, COLORS, time_axis, savefig
from kplot.utils.style import _style, _CYAN
from kplot.utils.surface import FLUID, GEOMETRY, MAGNETIC, Surface, run, save_centers, stack


# =============================================================
# Defaults.
# =============================================================
DEFAULT_RADIUS = 300.0
DEFAULT_DFLOOR = 3e-15
DEFAULT_JOBNAME = "bns"


# =============================================================
# Fields, criteria, bins, and scalars.
# =============================================================
FIELDS  = FLUID + ('s_00', 'temperature') + MAGNETIC + GEOMETRY
CRITS   = ('geo', 'Ber')
V_FAST  = 0.6 # fast ejecta [c]
S_SHOCK = 10.0 # shocked ejecta [kB/baryon]

BINS = {
  'vinf':        (0.0, 1.0, 0.01),  # [c]
  'Ye':          (0.0, 0.6, 0.01),
  'entropy':     (0.0, 100.0, 1.0), #[kb/baryon]
  'temperature': (-2.5, 1.5, 0.05), #log10(T [MeV])
  'sigma':       (-16.0, 0.0, 0.1), # log10(b^2/rho)
  'B':           (4.0, 14.0, 0.1),  # log10(b [G])
  'eme':         (10.0, 28.0, 0.1), # log10(e_ME [erg/cm^3])
  'phi':         (0.0, 360.0, 5.0), # [deg]
  'phi_fast':    (0.0, 360.0, 5.0), # [deg], only v_inf > V_FAST
}

# Scalars: integrated over the ejecta, and mass-weighted averages.
TOTALS = {'M_ej': 'Msun', 'M_fast': 'Msun', 'M_shocked': 'Msun', 'M_tidal': 'Msun',
          'E_kin': 'erg'}
AVERAGES = {'Ye': '-', 'vinf': 'c', 'entropy': 'kB/baryon', 'temperature': 'MeV', 'B': 'G',
            'theta_rms': 'deg', 'f_Tfloor': '-'}


# =============================================================
# Plotting defaults.
# =============================================================
LINES  = {
  'geo': dict(color=COLORS[2], label='geodesic'),
  'Ber': dict(color=COLORS[1], ls='--', label='Bernoulli'),
}
LABELS = {
  'vinf':        r'$v_\infty$ [$c$]',
  'Ye':          r'$Y_e$',
  'theta':       r'$\theta$ [deg]',
  'entropy':     r'$s$ [$k_\mathrm{B}$/baryon]',
  'temperature': r'$\log_{10}(T$ [MeV]$)$',
  'phi':         r'$\phi$ [deg]',
  'B':           r'$\log_{10}(B$ [G]$)$',
  'sigma':       r'$\log_{10}(b^2/\rho)$',
  'eme':         r'$\log_{10}(e_\mathrm{ME}$ [erg cm$^{-3}$]$)$',
}

MAPS  = ('vinf', 'Ye', 'entropy', 'theta') # time-quantity maps
MOVIE = ('Ye', 'vinf', 'entropy')          # quantity-theta movie (per_iteration_out)
RATE  = r'$\dot M_\mathrm{ej}$ per bin [$M_\odot\,\mathrm{ms}^{-1}$]'


# =============================================================
# Compute.
# =============================================================
def _compute(s: Surface, ctx: dict) -> dict:
  """
  Ejection rates, flux-weighted sums of the scalars and histograms on the surface.

  Parameters:
  s (Surface): Extraction surface of one snapshot.
  ctx (dict): 'eos', 'dfloor', 'edges' and 't_stop'.

  Returns:
  {criterion: {scalar: sum}, (criterion, quantity): histogram (Nbins, Ntheta)}.
  """
  eos = ctx['eos']
  dens, ye, temp = s['dens'], s['s_00'], s['temperature']
  f   = fluid(s.metric, s.alpha, s.beta, s.vel, s.bcc)
  ur  = s.radial(f['u_up'])
  ent = entropy(eos, dens, ye, temp)
  B   = np.sqrt(f['b2']) * B_UNIT
  eme = 0.5 * sum(b**2 for b in s.bcc) * P_UNIT
  log = lambda x: np.log10(np.maximum(x, 1e-30))

  # Mass flux through the surface and asymptotic Lorentz factor
  # (matter unbound if > 1).
  rate  = np.where((ur > 0) & (dens > ctx['dfloor']),
                  dens * ur * sqrt_det(s.metric) * s.alpha * s.dA, 0.0)
  gamma = {
    'geo': -f['u_t'],
    'Ber': -enthalpy(eos, dens, ye, temp) * f['u_t'] / eos['h_min']
  }

  out = {}
  for crit, g in gamma.items():
    m = (g > 1) & (rate > 0)
    w, g = rate[m], g[m]
    v = np.sqrt(1.0 - g**-2)
    out[crit] = {name: np.sum(w * x) for name, x in {
      'M_ej':      1.0,
      'M_fast':    v > V_FAST,
      'M_shocked': ent[m] > S_SHOCK,
      'M_tidal':   ent[m] <= S_SHOCK,
      'E_kin':     (g - 1.0) * MSUN_CGS * CLIGHT_CGS**2,
      'Ye':        ye[m],
      'vinf':      v,
      'entropy':   ent[m],
      'temperature': temp[m],
      'B':           B[m],
      'theta_rms':   (90.0 - np.degrees(s.theta[m]))**2, # from the orbital plane
      'f_Tfloor':    temp[m] < 1.01 * eos['t_min'],
    }.items()}
  
    if s.time > ctx['t_stop']:
      continue
    phi = np.degrees(s.phi[m]) % 360.0
    values = {'vinf': v, 'Ye': ye[m], 'entropy': ent[m], 'temperature': log(temp[m]),
              'sigma': log(f['b2'][m] / dens[m]), 'B': log(B[m]), 'eme': log(eme[m]),
              'phi': phi, 'phi_fast': phi}
    for name, x in values.items():
      edges = ctx['edges'][name]
      wx = w * (v > V_FAST) if name == 'phi_fast' else w
      out[crit, name] = np.histogram2d(
        np.clip(x, edges[0], edges[-1]), s.theta[m],
        bins=[edges, s.theta_edges], weights=wx)[0].astype('f4')
  
  out['theta_edges'] = np.degrees(s.theta_edges)
  return out


# =============================================================
# Analyze.
# =============================================================
def analyze(sph_dirs: list[str], eos_table: str, output_dir: str,
            radius: float = DEFAULT_RADIUS, dfloor: float = DEFAULT_DFLOOR,
            t_merger: float | None = None, t_post_ms: float | None = None,
            jobname: str = DEFAULT_JOBNAME, n_workers: int | None = None, 
            widths: dict | None = None, per_iteration_out: bool = False) -> None:
  """
  Run the ejecta analysis over every snapshot found in sph_dirs.

  Parameters:
  sph_dirs (list[str]): AthenaK output-XXXX/sph directories (all treated as one run).
  eos_table (str): Path to the PyCompOSE HDF5 EOS table (must match the simulation EOS).
  output_dir (str): Directory the outputs are written to.
  radius (float): SPH extraction radius [M_sun]; must have mhd_w_bcc/adm/z4c output.
  dfloor (float): Density floor used in the simulation [code units].
  t_merger (float): Merger time [M_sun].
  t_post_ms (float): Scalars and histograms stop this long after the merger [ms];
                     None (or no t-merger) for the whole run.
  jobname (str): AthenaK job name prefixing the VTK files.
  n_workers (int): Worker processes for the snapshot loop (default: min(8, cpu_count())).
  widths (dict): Bin widths {quantity: width} replacing those in BINS.
  per_iteration_out (bool): Also write the histograms of every snapshot.

  Returns:
  None.
  """
  t_stop = np.inf
  if t_merger is not None and t_post_ms is not None:
    t_stop = t_merger + t_post_ms / MSUN_TO_MS
  
  edges = {}
  for name, (lo, hi, width) in BINS.items():
    width = (widths or {}).get(name) or width
    edges[name] = np.linspace(lo, hi, round((hi - lo) / width) + 1)

  results = run(sph_dirs, jobname, radius, _compute, fields=FIELDS,
                n_workers=n_workers,
                ctx=dict(eos=load_eos(eos_table), dfloor=dfloor, edges=edges,
                         t_stop=t_stop))[float(radius)]

  time = stack(results, 'time')
  n    = int(np.sum(time <= t_stop)) # snapshots up to this point
  if n < 2:
    raise RuntimeError(f"Only {n} snapshots up to t_stop = {t_stop:g} M_sun (data: "
                       f"t = {time[0]:g} .. {time[-1]:g} M_sun)!")
  os.makedirs(output_dir, exist_ok=True)

  # Time series.
  save_centers(Path(output_dir, "sphere_center_ejecta.txt"), results)
  table = {'time': time,
           't_post_ms': (time - (np.nan if t_merger is None else t_merger)) * MSUN_TO_MS}
  
  for crit in CRITS:
    now = {k: np.array([r[crit][k] for r in results]) for k in (*TOTALS, *AVERAGES)}
    cum = {k: cumulative_trapezoid(x, time, initial=0.0) for k, x in now.items()}
    table[f'Mdot_{crit}']      = now['M_ej']
    table[f'Mdot_fast_{crit}'] = now['M_fast']
    with np.errstate(invalid='ignore', divide='ignore'):
      for d, tag in ((now, '_now'), (cum, '')):
        for k in AVERAGES:
          avg = d[k] / d['M_ej'] # NAN without ejecta
          table[f'{k}{tag}_{crit}'] = np.sqrt(avg) if k == 'theta_rms' else avg
    table.update({f'{k}_{crit}': cum[k] for k in TOTALS})
  np.savetxt(Path(output_dir, "ejecta_timeseries.txt"), 
             np.column_stack(list(table.values())), header=' '.join(table), fmt='%.6e')
  
  # Scalars at t_stop.
  with open(Path(output_dir, 'ejecta_scalars.txt'), 'w') as f:
    f.write(f"# r = {radius:g} M_sun, t_merger = {t_merger} M_sun, "
            f"t = {time[0]:.2f} - {time[n-1]:.2f} M_sun\n")
    head = f"# {'name':<12} {'geo':>13} {'Ber':>13}  unit"
    f.write(head + "\n")
    print("   " + head[1:])
    f.write(f"# {'name':<12} {'geo':>13} {'Ber':>13}  unit\n")
    for k, unit in (TOTALS | AVERAGES).items():
      geo, Ber = (table[f'{k}_{crit}'][n-1] for crit in CRITS)
      f.write(f"{k:<14} {geo:13.6e} {Ber:13.6e}  {unit}\n")
      print(f"    {k:<14} {geo:13.6e} {Ber:13.6e}  {unit}")

  # Histograms.
  with h5py.File(Path(output_dir, 'ejecta_histograms.h5'), 'w') as f:
    f['time']        = time[:n]
    f['theta/edges'] = results[0]['theta_edges']
    for name in BINS:
      f[f'{name}/edges'] = edges[name]
      for crit in CRITS:
        h = stack(results[:n], (crit, name)) # (Nt, Nbins, Ntheta)
        mass = np.trapezoid(h, time[:n], axis=0)
        f[f'{name}/{crit}'] = mass.sum(axis=1)
        f[f'{name}/{crit}_theta'] = mass
        f[f'{name}/{crit}_rate']  = h.sum(axis=2)
        if per_iteration_out:
          f.create_dataset(f'{name}/{crit}_theta_rate', data=h, compression='gzip')
        if name == 'vinf':
          f[f'theta/{crit}'] = mass.sum(axis=0)
          f[f'theta/{crit}_rate'] = h.sum(axis=1)
  print(f"    Wrote the ejecta analysis to {_style(output_dir, _CYAN)}...")


# =============================================================
# Plotting.
# =============================================================
@mpl.rc_context(STYLE)
def plot(output_dir: str, radius: float, t_merger: float | None = None,
         n_spheres: int = 6) -> None:
  """
  Plot the outputs of the ejecta analysis: mass histograms,
  ejection rate and cumulative mass, and sphere drift.

  Parameters:
  output_dir (str): Directory of analysis outputs.
  radius   (float): Extraction radius [Msun].
  t_merger (float): Merger time [Msun].
  n_spheres  (int): Number of spheres drawn in the drift plot.
  
  Returns:
  None.
  """
  t_ms, t_label = time_axis(t_merger)
  t_name = t_label.replace(' [ms]', '')
  path = lambda name: Path(output_dir, name)

  # Mass histograms.
  fig, axes = plt.subplots(3, 3, figsize=(15, 12))
  with h5py.File(path('ejecta_histograms.h5'), 'r') as f:
    t_end = f['time'][-1]
    for ax, (name, label) in zip(axes.flat, LABELS.items()):
      for crit, kw in LINES.items():
        ax.stairs(f[f'{name}/{crit}'][:], f[f'{name}/edges'][:], **kw)
      ax.set_yscale('log')
      ax.set_ylim(bottom=1e-6 * ax.get_ylim()[1])
      ax.set(xlabel=label, ylabel=r'$M_\mathrm{ej}$ per bin [$M_\odot$]')
  axes[0,0].legend(frameon=False)
  fig.suptitle(rf'$R = {radius:g}\,M_\odot$, {t_name} = {t_ms(t_end):.1f} ms')
  savefig(fig, path('ejecta_histograms.png'))

  # Ejection rate and cumulative mass.
  d = np.genfromtxt(path('ejecta_timeseries.txt'), names=True)
  t = t_ms(d['time'])
  fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8,7), sharex=True)
  for crit, kw in LINES.items():
    ax1.plot(t, d[f'Mdot_{crit}'] / MSUN_TO_MS, **kw)
    ax2.plot(t, d[f'M_ej_{crit}'], **kw)
  for ax in (ax1, ax2):
    ax.axvline(t_ms(t_end), color='grey', ls=":", lw=0.8)
  ax1.set_ylabel(r'$\dot M_\mathrm{ej}$ [$M_\odot\,\mathrm{ms}^{-1}$]')
  ax1.set_title(rf'$R = {radius:g}\,M_\odot$')
  ax1.legend(frameon=False)
  ax2.set(xlabel=t_label, ylabel=r'$M_\mathrm{ej}$ [$M_\odot$]', xlim=(t[0], t[-1]))
  savefig(fig, path('ejecta_mass.png'))

  # Sphere drift in the xy plane.
  c   = np.loadtxt(path('sphere_center_ejecta.txt'))
  idx = np.linspace(0, len(c) - 1, n_spheres).astype(int)
  fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 6.5))
  for i, alpha in zip(idx, np.linspace(0.15, 1.0, n_spheres)):
    ax.add_patch(plt.Circle(c[i,1:3], radius, fill=False, color=COLORS[2], alpha=alpha,
                            label=f'{t_ms(c[i,0]):.1f} ms'))
  
  for a in (ax, ax2):
    a.plot(c[:,1], c[:,2], color='k', lw=0.8)
    a.plot(*c[idx,1:3].T, 'k.', ms=6)
    a.set_aspect('equal', adjustable='datalim')
    a.set(xlabel=r'$x$ [$M_\odot$]', ylabel=r'$y$ [$M_\odot$]')
  ax.indicate_inset_zoom(ax2, edgecolor='grey')
  ax.legend(frameon=False, title=t_name, fontsize=11, loc='lower center',
            bbox_to_anchor=(0.5, 0.08))
  savefig(fig, path('ejecta_center.png'))

  # Ejection rate per bin over time.
  with h5py.File(path('ejecta_histograms.h5'), 'r') as f:
    t = t_ms(f['time'][:])
    fig, axes = plt.subplots(len(MAPS), 2, figsize=(13, 3 * len(MAPS)), sharex=True,
                             layout='constrained', sharey='row')
    for row, name in zip(axes, MAPS):
      e = f[f'{name}/edges'][:]
      rate = {crit: f[f'{name}/{crit}_rate'][:].T / MSUN_TO_MS for crit in CRITS}
      vmax = max(r.max() for r in rate.values())
      norm = LogNorm(1e-5 * vmax, vmax)
      for ax, crit in zip(row, CRITS):
        mesh = ax.pcolormesh(t, 0.5 * (e[1:] + e[:-1]), np.ma.masked_less(rate[crit], norm.vmin),
                             norm=norm, shading='nearest')
      row[0].set(ylabel=LABELS[name])
      fig.colorbar(mesh, ax=row, label=RATE, pad=0.01)
    for ax, crit in zip(axes[0], CRITS):
      ax.set_title(LINES[crit]['label'])
    for ax in axes[-1]:
      ax.set_xlabel(t_label)
    savefig(fig, path('ejecta_maps.png'), tight=False)

    # Movie of the quantity-theta maps.
    if f'{MOVIE[0]}/geo_theta_rate' not in f:
      return
    frames = path('frames') / 'theta_maps'
    frames.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, len(MOVIE), figsize=(4.5 * len(MOVIE), 9.5), sharey=True,
                             sharex='col', layout='constrained')
    meshes = []
    for col, name in zip(axes.T, MOVIE):
      h = {crit: f[f'{name}/{crit}_theta_rate'][:] / MSUN_TO_MS for crit in CRITS}
      vmax = max(x.max() for x in h.values())
      norm = LogNorm(1e-5 * vmax, vmax)
      for ax, crit in zip(col, CRITS):
        mesh = ax.pcolormesh(f[f'{name}/edges'][:], f['theta/edges'][:],
                             np.ma.masked_less(h[crit][0].T, norm.vmin), norm=norm)
        meshes.append((mesh, h[crit], norm.vmin))
        ax.text(0.04, 0.96, LINES[crit]['label'], transform=ax.transAxes, va='top', fontsize=13,
                bbox=dict(fc="white", ec="none", alpha=0.8))
      col[-1].set_xlabel(LABELS[name])
      fig.colorbar(mesh, ax=col, label=RATE, location='top', pad=0.01)
    for ax in axes[:,0]:
      ax.set_ylabel(r'$\theta$ [deg]')
    title = fig.suptitle(' ')
    fig.canvas.draw()
    fig.set_layout_engine('none')
    for i in range(len(t)):
      for mesh, h, vmin in meshes:
        mesh.set_array(np.ma.masked_less(h[i].T, vmin))
      title.set_text(rf'$R = {radius:g}\,M_\odot$, {t_name} = {t[i]:.2f} ms')
      fig.savefig(frames / f'ejecta_theta_{i:05d}.png', dpi=100)
    plt.close(fig)
  make_movies(path('frames'), Path(output_dir), prefix='ejecta', delete_frames=True)


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  Command-line entry point of the ejecta analysis.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  None.
  """
  p = sphere_parser(__doc__, radius=DEFAULT_RADIUS)
  p.add_argument("--eos-table", required=True,
                  help="PyCompOSE HDF5 EOS table matching the simulation EOS.")
  p.add_argument("--dfloor", type=float, default=DEFAULT_DFLOOR,
                  help=f"Simulation density floor [code units]. "
                      f"Default: {DEFAULT_DFLOOR:g}.")
  p.add_argument("--t-merger", type=float, default=None, help="Merger time [M_sun].")
  p.add_argument("--t-post-ms", type=float, default=25.0,
                  help="Scalars and histograms stop this long after the merger [ms] "
                       "(needs --t-merger, otherwise whole run). Default: 25.")
  p.add_argument("--per_iteration_out", type=bool_arg, nargs='?', const=True,
                  default=False,
                  help="Also store the theta histograms of every snapshot. Default: False.")
  args = p.parse_args(argv)
  analyze(**vars(args))
  plot(args.output_dir, args.radius, args.t_merger)


if __name__ == '__main__':
  main()
