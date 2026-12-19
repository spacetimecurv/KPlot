"""
SANE/MAD state and neutrino cooling efficiency of the post-merger disk, from
spherical extraction surfaces centred on the black hole.

Per snapshot and extraction radius R the analysis integrates over the sphere

    Mdot         = - oint alpha sqrt(gamma) rho u^r r^2 dOmega  net accretion rate (> 0: inflow)
    Mdot_in, Mdot_out                                        inflowing / outflowing parts alone
    Phi          = 1/2 oint |sqrt(gamma) B^r| r^2 dOmega     magnetic flux threading one hemisphere
    Phi_N, Phi_S = oint_{N,S} sqrt(gamma) B^r r^2 dOmega     signed flux through each hemisphere

    L_nu         = sum_s oint (alpha F^r_s - beta^r E_s) r^2 dOmega  net neutrino luminosity
                                                             (all species, kplot.sphere.neutrinos)

and the plot step forms, with window averages <.> over t_avg,

    phi = <Phi> / sqrt(<Mdot> r_g^2)    dimensionless flux, r_g = M_BH
    eta = <L_nu> / (<Mdot> c^2)         neutrino cooling efficiency

L_nu is the net luminosity through the same sphere as Mdot, i.e. the cooling of the
region inside R; it needs M1 moments (rad_m1_moments) at R, e.g. from 3D sph output.

Outputs (written to --output-dir):
  mad.h5            one group per requested radius, 'r<radius>', holding
                      attrs   radius (stored surface), radius_requested [Msun]
                      time    [Msun] (Nt)
                      Mdot, Mdot_in, Mdot_out, Phi, Phi_N, Phi_S [code units] (Nt)
                      Lnu     [erg/s] (Nt; only with the M1 moments)
                      center  sphere center xc, yc, zc [Msun] (Nt x 3)
                    and, from the plot step, a subgroup 'derived' with
                      time, M_BH, Mdot_Msun_s, phi_HL, phi_G, phi_G_in, Lnu [erg/s], eta
  mad.png           (plot step) <Mdot>, phi and eta vs time, one line per radius

Reading the output:
  import h5py
  with h5py.File("mad.h5", "r") as f:
    print(list(f))                       # ['r25', 'r50', 'r100']
    g = f["r50"]
    t, mdot, phi = g["time"][:], g["Mdot"][:], g["Phi"][:]
    lnu = g["Lnu"][:] if "Lnu" in g else None
    if "derived" in g:                   # written by the plot step
      d = g["derived"]
      t_avg_ms = d.attrs["t_avg_ms"]
      phi_G, eta = d["phi_G"][:], d["eta"][:]

Command line:
    kplot-sphere-mad --sph-dir DIR [--sph-dir DIR ...] --output-dir DIR \
        --radius 25 --radius 50 --radius 100 \
        [--no-neutrinos] [--plot --horizon-file F --t-merger T]
    kplot-sphere-mad --output-dir DIR --plot-only --horizon-file F ...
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

# KPlot utility.
from kplot.sphere.neutrinos import M1_FIELDS, _compute as _nu_compute
from kplot.system.horizon import HorizonFinder
from kplot.utils.cli import require_sph, sphere_parser
from kplot.utils.constants import CODE_POWER_CGS, MSUN_TO_MS, MSUN_TO_S
from kplot.utils.grmhd import fluid, sqrt_det
from kplot.utils.plotting import COLORS, STYLE, savefig, time_axis
from kplot.utils.surface import MHD_FIELDS, Surface, nearest_radii, run, stack
from kplot.utils.style import _style, _DIM, _BOLD, _CYAN


# =============================================================
# Defaults.
# =============================================================
DEFAULT_RADII = (25.0, 50.0, 100.0)
DEFAULT_JOBNAME = "bns"
DEFAULT_T_AVG_MS = 5.0
OUTPUT_FILE = 'mad.h5'

# Gaussian / Heaviside-Lorentz field units: B_G = sqrt(4pi) B_HL.
HL_TO_GAUSS = np.sqrt(4.0 * np.pi)

# MAD saturation of the dimensionless flux in Gaussian units (Tchekhovskoy et al.
# 2011); ~ 15 in Heaviside-Lorentz units.
PHI_MAD_GAUSS = 50.0

# NDAF reference efficiency for Mdot ~ 0.01 - 1 M_sun/s.
ETA_NDAF = 0.06

COLUMNS = ('Mdot', 'Mdot_in', 'Mdot_out', 'Phi', 'Phi_N', 'Phi_S')
DERIVED = ('time', 'M_BH', 'Mdot_Msun_s', 'phi_HL', 'phi_G', 'phi_G_in', 'Lnu', 'eta')


# =============================================================
# Compute.
# =============================================================
def _compute(s: Surface, neutrinos: bool) -> dict:
  """
  Accretion rates, magnetic fluxes and the neutrino luminosity through the surface.

  Parameters:
  s (Surface): Extraction surface of one snapshot.
  neutrinos (bool): Also compute the net neutrino luminosity (needs the M1 moments).

  Returns:
  {'Mdot', 'Mdot_in', 'Mdot_out', 'Phi', 'Phi_N', 'Phi_S'(, 'Lnu')}.
  """
  f = fluid(s.metric, s.alpha, s.beta, s.vel)
  dA = s.dA
  mass_flux = sqrt_det(s.metric) * s.alpha * s['dens'] * s.radial(f['u_up']) * dA
  flux_B = s.radial(s.bcc) * dA
  north = s.theta < 0.5 * np.pi
  out = {
    'Mdot':     -mass_flux.sum(),
    'Mdot_in':  -mass_flux[mass_flux < 0].sum(),
    'Mdot_out': mass_flux[mass_flux > 0].sum(),
    'Phi':      0.5 * np.abs(flux_B).sum(),
    'Phi_N':    flux_B[north].sum(),
    'Phi_S':    flux_B[~north].sum(),
  }
  if neutrinos:
    out['Lnu'] = float(np.sum(_nu_compute(s, None)['Lnu_E']))
  return out


# =============================================================
# Analyze.
# =============================================================
def analyze(sph_dirs: list[str], output_dir: str, radii: float | list = DEFAULT_RADII,
            jobname: str = DEFAULT_JOBNAME, n_workers: int | None = None,
            rel_tol: float = 0.05, neutrinos: bool = True) -> None:
  """
  Run the accretion-rate / magnetic-flux / neutrino-luminosity analysis over every snapshot found in sph_dirs,
  for all radii at once, and write them to one HDF5 file.

  Parameters:
  sph_dirs (list[str]): AthenaK output-XXXX/sph directories (all treated as one run).
  output_dir (str): Directory the outputs are written to.
  radii (float | list): SPH extraction radii [M_sun]; need mhd_w_bcc/adm/z4c output.
                        A snapshot is used at every radius it holds, so the radii may
                        cover different time spans.
  jobname (str): AthenaK job name prefixing the VTK files.
  n_workers (int): Worker processes for the snapshot loop (default: min(8, cpu_count())).
  rel_tol (float): Largest relative distance to the nearest stored surface.
  neutrinos (bool): Also compute the neutrino luminosity; needs rad_m1_moments at the radii.

  Returns:
  None.
  """
  fields = MHD_FIELDS + (M1_FIELDS if neutrinos else ())
  stored = nearest_radii(sph_dirs, jobname, radii, fields, rel_tol)
  res = run(sph_dirs, jobname, list(stored.values()), _compute, ctx=neutrinos,
            fields=fields, n_workers=n_workers)

  os.makedirs(output_dir, exist_ok=True)
  with h5py.File(Path(output_dir, OUTPUT_FILE), 'w') as f:
    f.attrs['units'] = 'code units (G = c = M_sun = 1, Heaviside-Lorentz B)'
    for r_req, r in stored.items():
      if not res[r]:
        print(f"  {_style('$', _DIM)} r = {r:g}: no snapshots; skipping.")
        continue
      g = f.create_group(f'r{r_req:g}')
      g.attrs['radius'] = r
      g.attrs['radius_requested'] = r_req
      g['time'] = stack(res[r], 'time')
      for k in COLUMNS + (('Lnu',) if neutrinos else ()):
        g[k] = stack(res[r], k)
      g['center'] = stack(res[r], 'center')
      print(f"  {_style('$', _DIM)} r = {r:g}: {_style(len(res[r]), _BOLD)} snapshots, "
            f"peak Mdot = {g['Mdot'][:].max():.4e}, peak Phi = {g['Phi'][:].max():.4e} "
            "(code units)")

  print(f'  {_style("$", _DIM)} All outputs saved to {_style(output_dir, _CYAN)}')


# =============================================================
# Inputs of the plot step.
# =============================================================
def running_mean(t: np.ndarray, y: np.ndarray, width: float) -> np.ndarray:
  """
  Centred running mean of y(t) over a window of width in t. The samples need
  not be equally spaced; NaNs are ignored.

  Parameters:
  t (np.ndarray): Sorted times.
  y (np.ndarray): Values.
  width (float): Window width (<= 0 returns y).

  Returns:
  The running mean.
  """
  if width <= 0:
    return y.copy()
  lo = np.searchsorted(t, t - 0.5 * width, side='left')
  hi = np.searchsorted(t, t + 0.5 * width, side='right')
  ok = np.isfinite(y)
  csum = np.concatenate([[0.0], np.cumsum(np.where(ok, y, 0.0))])
  cnt  = np.concatenate([[0],   np.cumsum(ok)])
  n = cnt[hi] - cnt[lo]
  with np.errstate(invalid='ignore', divide='ignore'):
    return np.where(n > 0, (csum[hi] - csum[lo]) / n, np.nan)


def derive(mad: dict, bh: tuple, t_avg: float = 0.0) -> dict:
  """
  phi and eta on the snapshot times of mad.

  Parameters:
  mad (dict): One radius of the analyze output ('Lnu' optional).
  bh (tuple): Time and black hole mass history [M_sun].
  t_avg (float): Averaging window [M_sun].

  Returns:
  The derived time series (running means, phi, eta, ...).
  """
  t = mad['time']
  t_bh, m_hist = bh
  M = np.interp(t, t_bh, m_hist, left=np.nan, right=m_hist[-1])

  mdot    = running_mean(t, mad['Mdot'], t_avg)
  mdot_in = running_mean(t, mad['Mdot_in'], t_avg)
  Phi     = running_mean(t, mad['Phi'], t_avg)

  with np.errstate(invalid='ignore', divide='ignore'):
    # phi is undefined where the sphere has net outflow.
    phi_hl = np.where(mdot > 0, Phi / np.sqrt(mdot * M**2), np.nan)
    phi_in = Phi / np.sqrt(mdot_in * M**2) * HL_TO_GAUSS

  eta = lnu = np.full_like(t, np.nan)
  if 'Lnu' in mad:
    lnu = running_mean(t, mad['Lnu'], t_avg)
    with np.errstate(invalid='ignore', divide='ignore'):
      eta = np.where(mdot > 0, lnu / (mdot * CODE_POWER_CGS), np.nan)

  return {'time': t, 'M_BH': M, 'Mdot_Msun_s': mdot / MSUN_TO_S, 'phi_HL': phi_hl,
          'phi_G': phi_hl * HL_TO_GAUSS, 'phi_G_in': phi_in, 'Lnu': lnu, 'eta': eta}


# =============================================================
# Plotting.
# =============================================================
@mpl.rc_context(STYLE)
def plot(output_dir: str, horizon: HorizonFinder, t_merger: float | None = None,
         t_avg_ms: float = DEFAULT_T_AVG_MS) -> None:
  """
  Store the derived quantities in mad.h5 and plot <Mdot>, phi and eta (mad.png).

  Parameters:
  output_dir (str): Analysis directory; the outputs go there too.
  horizon (HorizonFinder): HorizonFinder object.
  t_merger (float): Merger time [M_sun]; only times t >= t_merger are used and the time
                    axis is t - t_merger [ms].
  t_avg_ms (float): Averaging window [ms].

  Returns:
  None.
  """
  path = Path(output_dir, OUTPUT_FILE)
  if not path.is_file():
    print(f"  {_style('$', _DIM)} No MAD output found; skipping.")
    return
  
  bh = horizon.mass_history()
  if bh is None:
    print(f"  {_style("$", _DIM)} No horizon data; skipping MAD plots.")
    return
  print(f'  {_style("$", _DIM)} M_BH: {bh[1][0]:.4f} -> {bh[1][-1]:.4f} M_sun')

  t_avg = t_avg_ms / MSUN_TO_MS

  derived = {}
  with h5py.File(path, 'a') as f:
    for g in sorted(f.values(), key=lambda g: g.attrs['radius']):
      radius = float(g.attrs['radius'])
      mad = {k: g[k][:] for k in ('time',) + COLUMNS + ('Lnu',) if k in g}
      if 'Lnu' not in mad:
        print(f"  {_style('$', _DIM)} r = {radius:g}: no neutrino luminosity; skipping eta.")
      if t_merger is not None:
        keep = mad['time'] >= t_merger
        mad = {k: v[keep] for k, v in mad.items()}
      if not mad['time'].size:
        print(f"  {_style('$', _DIM)} r = {radius:g}: no snapshot after the merger; skipping.")
        continue
      d = derived[radius] = derive(mad, bh, t_avg)

      if 'derived' in g:
        del g['derived']
      sub = g.create_group('derived')
      sub.attrs['t_avg_ms'] = t_avg_ms
      for k in DERIVED:
        sub[k] = d[k]

      med = lambda x: np.nanmedian(x) if np.isfinite(x).any() else np.nan
      print(f"  {_style('$', _DIM)} r = {radius:g}: median <Mdot> = {med(d['Mdot_Msun_s']):.3g} "
            f"M_sun/s, median phi_G = {med(d['phi_G']):.3g}, median eta = {med(d['eta']):.3g}")

  if not derived:
    print(f"  {_style('$', _DIM)} Nothing to plot.")
    return

  t_ms, xlabel = time_axis(t_merger)
  color = {r: COLORS[i % len(COLORS)] for i, r in enumerate(derived)}
  has_eta = any(np.isfinite(d['eta']).any() for d in derived.values())

  npanel = 3 if has_eta else 2
  fig, axes = plt.subplots(npanel, 1, figsize=(10, 3.5 * npanel), sharex=True)

  ax = axes[0]
  for r, d in derived.items():
    ax.plot(t_ms(d['time']), d['Mdot_Msun_s'], color=color[r], label=rf'$R = {r:.4g}\,M_\odot$')
  ax.set_yscale('log', nonpositive='mask')
  ax.set_ylabel(r'$\langle\dot M\rangle$ [$M_\odot\,\mathrm{s}^{-1}$]')
  ax.legend(frameon=False, ncol=len(derived), loc='lower center', bbox_to_anchor=(0.5, 1.0))

  ax = axes[1]
  for r, d in derived.items():
    ax.plot(t_ms(d['time']), d['phi_G'], color=color[r])
    ax.plot(t_ms(d['time']), d['phi_G_in'], color=color[r], lw=1.0, ls=':')
  ax.axhline(PHI_MAD_GAUSS, color='gray', ls='--', lw=1.0)
  ax.text(0.01, PHI_MAD_GAUSS, ' MAD', color='gray', va='bottom', fontsize=12,
          transform=ax.get_yaxis_transform())
  ax.set_yscale('log')
  ax.set_ylabel(r'$\phi_B$')

  if has_eta:
    ax = axes[2]
    for r, d in derived.items():
      ax.plot(t_ms(d['time']), d['eta'], color=color[r])
    ax.axhline(ETA_NDAF, color='gray', ls='--', lw=1.0)
    ax.text(0.01, ETA_NDAF, ' NDAF', color='gray', va='bottom', fontsize=12,
            transform=ax.get_yaxis_transform())
    ax.set_yscale('log')
    ax.set_ylabel(r'$\eta = L_\nu / \langle\dot M\rangle c^2$')

  axes[-1].set_xlabel(xlabel)
  savefig(fig, Path(output_dir, 'mad.png'))


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  Command-line entry point of the MAD analysis.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  None.
  """
  p = sphere_parser(__doc__, radii=DEFAULT_RADII, plot=True)
  p.add_argument("--horizon-file", default=None,
                 help="AthenaK horizon summary (<job>.horizon_summary_0.txt) giving "
                      "M_BH(t) for r_g.")
  p.add_argument("--no-neutrinos", action="store_true",
                 help="Skip the neutrino luminosity (and eta), e.g. without M1 moments at "
                      "the radii.")
  p.add_argument("--t-avg", type=float, default=DEFAULT_T_AVG_MS,
                 help=f"Averaging window [ms] for Mdot, Phi and L_nu. "
                      f"Default: {DEFAULT_T_AVG_MS:g}.")
  args = p.parse_args(argv)
  require_sph(p, args)

  if not args.plot_only:
    analyze(args.sph_dirs, args.output_dir, radii=args.radii or DEFAULT_RADII,
            jobname=args.jobname, n_workers=args.n_workers, neutrinos=not args.no_neutrinos)
  if args.plot or args.plot_only:
    if args.horizon_file is None:
      p.error("plotting needs --horizon-file")
    plot(args.output_dir,
         HorizonFinder.from_file(args.horizon_file),
         t_merger=args.t_merger,
         t_avg_ms=args.t_avg)


if __name__ == '__main__':
  main()
