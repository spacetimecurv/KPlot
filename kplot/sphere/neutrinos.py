"""
Neutrino luminosity analysis from rad_m1_F / rad_m1_E / rad_m1_N spherical-surface
VTK outputs of AthenaK BNS simulations.

Per snapshot, needs the fields (from any sph output blocks, see kplot.utils.catalog):
  Fx:s, Fy:s, Fz:s   Eulerian energy flux per species    (rad_m1_F or rad_m1_moments)
  E:s, N:s           energy and number density           (rad_m1_E/N or rad_m1_moments)
  adm_gxx..adm_gzz   ADM 3-metric                        (adm)
  z4c_alpha, z4c_beta*  lapse and shift                  (z4c_alpha/beta* or z4c_gauge)

Physics
-------
Energy luminosity per species s:
    L_E,s(t) = int (alpha F^r_s - beta^r E_s) * r^2 dOmega
             [code units -> erg/s]
where F^i_s = gamma^ij F_j,s, using the stored M1 flux covector components.
The radial projection uses the metric-normalized coordinate radial covector
used by THC: rhat_i = r_i / sqrt(g^ij_4 r_i r_j), where g^ij_4 is the
spatial block of the inverse 4-metric.
E_s and F_i,s are already densitized M1 evolved variables, so no extra sqrt(gamma)
factor is applied in the surface integral.
This matches the THC/AthenaK M1 calc_E_flux expression.
The angular area integral uses the cell areas r^2 dOmega of Surface.cell_area.

Flux-weighted mean energy per species:
    <eps_s>(t) = int F^r_E,s * r^2 dOmega / int F^r_N,s * r^2 dOmega  -> MeV
THC constructs the denominator from the M1 number flux on the detector sphere.
The AthenaK SPH files used here store E_s, F_i,s, and N_s but not the reconstructed
number-current direction fnu^a, so the post-process uses the same radial transport
velocity as the energy luminosity:
    F^r_N,s ~ F^r_E,s * N_s / E_s.
This is exact when the energy and number currents are advected with the same
radial velocity, and is the appropriate free-streaming detector-sphere limit.

Species ordering (M1_TOTAL_NUM_SPECIES = 4):
    s = 0  nu_e      (electron neutrino)
    s = 1  nubar_e   (electron antineutrino)
    s = 2  nu_x      (heavy-flavour neutrino)
    s = 3  nubar_x   (heavy-flavour antineutrino)
Note: in bns_nurates, species 2 and 3 are symmetric (nux = anux).  The code
stores each separately; both are output here.

Example parfile output block:
    <outputXX>
    file_type  = sph
    variable   = rad_m1_moments
    dt         = 5.0
    radii      = 300.0, 400.0
    ntheta     = 256

Output files (written to --output-dir):
    neutrinos.h5    attrs t_merger [Msun] (NaN if not set), and one group per requested
                    radius, 'r<radius>', holding
                      attrs      radius (stored surface), radius_requested [Msun]
                      time       [Msun] (Nt)
                      t_post_ms  [ms] (Nt)
                      center     sphere center xc, yc, zc [Msun] (Nt x 3)
                      L_<sp>, L_total  energy luminosity [erg/s] (Nt)
                      Eav_<sp>         flux-weighted mean energy [MeV] (Nt)
                      theta            [deg] (Ntheta)
                      dEdtheta_<sp>    time-integrated dE_nu/dtheta [erg/rad] (Ntheta)
    neutrino_r<radius>.png  luminosity and mean energy, one figure per radius

Reading the output:
    import h5py
    with h5py.File("neutrinos.h5", "r") as f:
        print(list(f))                       # ['r300', 'r400']
        g = f["r300"]
        t, L_tot, L_nue = g["time"][:], g["L_total"][:], g["L_nue"][:]
        theta, dE_nue = g["theta"][:], g["dEdtheta_nue"][:]

Command line:
    kplot-sphere-neutrinos --sph-dir DIR [--sph-dir DIR ...] --output-dir DIR \
        --radius 300 [--radius 400 ...] [--t-merger T]
"""

# =============================================================
# Main.
# =============================================================
# Built-in libraries.
import os
from pathlib import Path

# Third-party libraries.
import h5py
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from athplot.utils.units import conv_energy, conv_luminosity, cactus, cgs

# KPlot utility.
from kplot.utils.cli import sphere_parser
from kplot.utils.constants import LENGTH_CM, MSUN_TO_MS, N_CODE_PER_FM3
from kplot.utils.grmhd import inverse
from kplot.utils.plotting import COLORS, STYLE, savefig, time_axis
from kplot.utils.style import _style, _BOLD, _CYAN, _DIM
from kplot.utils.surface import GEOMETRY, Surface, nearest_radii, run, stack


# =============================================================
# Defaults, fields, and species.
# =============================================================
# Species labels matching AthenaK's M1 ordering.
SPECIES  = ['nue', 'nua', 'nux', 'anux']
NSPECIES = len(SPECIES)
SP_LABEL = {'nue': r'$\nu_e$', 'nua': r'$\bar\nu_e$',
            'nux': r'$\nu_x$', 'anux': r'$\bar\nu_x$'}

DEFAULT_RADII = (300.0,)
OUTPUT_FILE = 'neutrinos.h5'
DEFAULT_JOBNAME = "bns"
EPS_MIN_MEV     = 0.5 # minimum avg. energy to guard
M1_FIELDS = tuple(f'{q}:{sp}' for sp in range(NSPECIES) for q in ('E', 'N', 'Fx', 'Fy', 'Fz'))
_M1_HINT = "\nAdd an sph output block with 'variable = rad_m1_moments' to the parfile."


# =============================================================
# Compute and helpers.
# =============================================================
def _radial_projection(V: list[np.ndarray], gu: tuple, alpha: np.ndarray, beta: list[np.ndarray],
                       pos: tuple) -> np.ndarray:
  """
  Project V^i along r_i / sqrt(g^ij_4 r_i r_j), matching THC; the spatial block
  of the inverse 4-metric is g^ij_4 = gamma^ij - beta^i beta^j / alpha^2.

  Parameters:
  V (list[np.ndarray]): Vector components V^i.
  gu (tuple): Inverse spatial metric (xx, xy, xz, yy, yz, zz).
  alpha (np.ndarray): Lapse.
  beta (list[np.ndarray]): Shift.
  pos (tuple): Position relative to the sphere center.

  Returns:
  Radial component of V.
  """
  (guxx, guxy, guxz, guyy, guyz, guzz), (bx, by, bz), (rx, ry, rz) = gu, beta, pos
  a2 = alpha**2
  rr_metric = np.sqrt((guxx - bx * bx / a2) * rx**2 + (guyy - by * by / a2) * ry**2 +
                      (guzz - bz * bz / a2) * rz**2 +
                      2.0 * (guxy - bx * by / a2) * rx * ry +
                      2.0 * (guxz - bx * bz / a2) * rx * rz +
                      2.0 * (guyz - by * bz / a2) * ry * rz)
  return (rx * V[0] + ry * V[1] + rz * V[2]) / rr_metric


def _compute(s: Surface, ctx: None) -> dict:
  """
  Neutrino luminosities and mean energies per species on the surface.

  Parameters:
  s (Surface): Extraction surface of one snapshot.
  ctx (None): Unused.

  Returns:
  {'Lnu_E', 'Eav', 'dLdtheta', 'theta'}.
  """
  gu = inverse(s.metric)
  guxx, guxy, guxz, guyy, guyz, guzz = gu
  alpha, beta, pos = s.alpha, s.beta, s.pos
  weights = s.cell_area
  theta_edges = s.theta_edges
  beta_r = _radial_projection(beta, gu, alpha, beta, pos)

  Lnu_E, Eav, dLdtheta = [], [], []
  for sp in range(NSPECIES):
    Fx, Fy, Fz = (s[f'F{k}:{sp}'] for k in 'xyz')
    E, N = s[f'E:{sp}'], s[f'N:{sp}']
    Fu = (guxx * Fx + guxy * Fy + guxz * Fz,
          guxy * Fx + guyy * Fy + guyz * Fz,
          guxz * Fx + guyz * Fy + guzz * Fz)
    radial_flux = alpha * _radial_projection(Fu, gu, alpha, beta, pos) - beta_r * E
    L_code = np.sum(radial_flux * weights)
    Lnu_E.append(conv_luminosity(cactus, cgs, L_code))

    # THC's detector mean energy is energy luminosity divided by number
    # luminosity.  The exact M1 number flux uses fnu^a, which is not stored
    # in the current SPH output, so use the same radial transport velocity
    # as the energy flux: F_N^r ~= F_E^r * N/E.
    eps_loc = np.divide(E, N * N_CODE_PER_FM3, out=np.zeros_like(E), where=N>0)
    eps_loc_mev = conv_energy(cactus, cgs, eps_loc) / (cgs.eV * 1e6)
    ok = (E > 0.0) & (eps_loc_mev > EPS_MIN_MEV)
    number_flux = np.where(ok, radial_flux * N * N_CODE_PER_FM3 / np.where(ok, E, 1.0), 0.0)
    L_ok = np.sum(np.where(ok, radial_flux, 0.0) * weights)
    Ndot_code = np.sum(number_flux * weights)
    Eav.append(conv_energy(cactus, cgs, L_ok / Ndot_code) / (cgs.eV * 1e6)
               if Ndot_code > 0.0 else 0.0)

    outgoing_L = np.where(radial_flux > 0.0, radial_flux, 0.0)
    dL_theta, _ = np.histogram(s.theta.ravel(), bins=theta_edges,
                               weights=(outgoing_L * weights).ravel())
    dLdtheta.append(dL_theta / np.diff(theta_edges))

  return {'Lnu_E': Lnu_E, 'Eav': Eav, 'dLdtheta': dLdtheta, 'theta': s.theta_1d}


# =============================================================
# Analyze.
# =============================================================
def analyze(sph_dirs: list[str], output_dir: str, radii: float | list = DEFAULT_RADII,
            t_merger: float | None = None, jobname: str = DEFAULT_JOBNAME,
            n_workers: int | None = None, rel_tol: float = 0.05) -> None:
  """
  Run the neutrino analysis over every snapshot found in sph_dirs.

  Parameters:
  sph_dirs (list[str]): AthenaK output-XXXX/sph directories.
  output_dir     (str): Directory the outputs are written to.
  radii (float | list): SPH extraction radii [M_sun]; need the M1 moments, metric and gauge.
  t_merger     (float): Merger time [Msun].
  jobname        (str): AthenaK job name prefixing the VTK files.
  n_workers      (int): Worker processes for the snapshot loop (default: min(8, cpu_count())).
  rel_tol      (float): Largest relative difference to the nearest stored surface.

  Returns:
  None.
  """
  stored = nearest_radii(sph_dirs, jobname, radii, M1_FIELDS + GEOMETRY, rel_tol)
  res = run(sph_dirs, jobname, list(stored.values()), _compute, fields=M1_FIELDS,
            nearest=GEOMETRY, n_workers=n_workers, hint=_M1_HINT)

  os.makedirs(output_dir, exist_ok=True)
  with h5py.File(Path(output_dir, OUTPUT_FILE), 'w') as f:
    f.attrs['t_merger'] = np.nan if t_merger is None else t_merger
    for r_req, r in stored.items():
      results = res[r]
      if not results:
        print(f"  {_style('$', _DIM)} r = {r:g}: no snapshots; skipping.")
        continue
      time     = stack(results, 'time')
      L        = stack(results, 'Lnu_E')
      Eav      = stack(results, 'Eav')
      dEdtheta = conv_energy(cactus, cgs, 1.0) * np.trapezoid(
        stack(results, 'dLdtheta'), time, axis=0)

      g = f.create_group(f'r{r_req:g}')
      g.attrs['radius'] = r
      g.attrs['radius_requested'] = r_req
      g['time']      = time
      g['t_post_ms'] = (time - f.attrs['t_merger']) * MSUN_TO_MS
      g['center']    = stack(results, 'center')
      for s, sp in enumerate(SPECIES):
        g[f'L_{sp}'] = L[:,s]
      g['L_total'] = L.sum(axis=1)
      for s, sp in enumerate(SPECIES):
        g[f'Eav_{sp}'] = Eav[:,s]
      g['theta'] = np.degrees(np.sort(results[0]['theta']))
      for s, sp in enumerate(SPECIES):
        g[f'dEdtheta_{sp}'] = dEdtheta[s]

      print(f"  {_style('$', _DIM)} r = {r:g}: {_style(len(time), _BOLD)} snapshots")
      print(f"    {'species':<8} {'max L [erg/s]':>14} {'last Eav [MeV]':>15}")
      for s, sp in enumerate(SPECIES):
        print(f"    {sp:<8} {L[:,s].max():14.3e} {Eav[-1,s]:15.2f}")
      print(f"    {'total':<8} {L.sum(axis=1).max():14.3e}")
  print(f"    Wrote the neutrino analysis to {_style(output_dir, _CYAN)}...")


# =============================================================
# Plotting.
# =============================================================
@mpl.rc_context(STYLE)
def plot(output_dir: str, t_merger: float | None = None) -> None:
  """
  Plot the neutrino luminosity and mean energy per species of analyze(), one figure
  per radius.

  Parameters:
  output_dir (str): Directory of analyze() outputs.
  t_merger (float): Merger time [Msun].

  Returns:
  None.
  """
  path = Path(output_dir, OUTPUT_FILE)
  if not path.is_file():
    print(f"  {_style('$', _DIM)} No neutrino output found; skipping.")
    return
  t_ms, t_label = time_axis(t_merger)
  with h5py.File(path, 'r') as f:
    for g in sorted(f.values(), key=lambda g: g.attrs['radius']):
      r = float(g.attrs['radius_requested'])
      t = t_ms(g['time'][:])
      L_tot = g['L_total'][:]
      fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8,7), sharex=True)
      ax1.plot(t, L_tot, color='k', label='total')
      for sp, color in zip(SPECIES, COLORS):
        ax1.plot(t, g[f'L_{sp}'][:], color=color, label=SP_LABEL[sp])
        Eav = g[f'Eav_{sp}'][:]
        ax2.plot(t, np.where(Eav > 0, Eav, np.nan), color=color)
      ax1.set(yscale='log', ylabel=r'$L_\nu$ [erg s$^{-1}$]', title=rf'$R = {r:g}\,M_\odot$')
      ax1.set_ylim(1e-3 * L_tot.max(), 3.0 * L_tot.max())
      ax1.legend(frameon=False, ncol=5, loc='lower right')
      ax2.set(xlabel=t_label, ylabel=r'$\langle \varepsilon_\nu\rangle$ [MeV]', xlim=(t[0], t[-1]))
      savefig(fig, Path(output_dir, f'neutrino_r{r:g}.png'))


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  Command-line entry point of the neutrino analysis.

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
          t_merger=args.t_merger, jobname=args.jobname, n_workers=args.n_workers)
  plot(args.output_dir, args.t_merger)


if __name__ == '__main__':
  main()
