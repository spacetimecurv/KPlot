"""
Plot ejecta and neutrino diagnostics produced by kplot.sphere.ejecta and
kplot.sphere.neutrinos.

Reads the .txt outputs from --output-dir and writes:
  fig_ejecta.pdf    (2x3 panel summary of the ejecta properties)
  fig_neutrino.pdf  (2 panels: neutrino luminosity + mean energy)
  (Optional): Poynting flux output, Ye-evolution, Ye-theta evolution,
              v_inf-evolution, v_inf-theta evolution

Command line:
    kplot-sphere-plot --output-dir DIR --t-merger T [--radius 300] [--from-merger]
"""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
import argparse
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

# Third-party libraries.
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Colormap, Normalize
from matplotlib.ticker import MultipleLocator

matplotlib.rcParams["text.usetex"] = False

# KPlot utility.
from kplot.utils.constants import CODE_POWER_CGS, MSUN_TO_MS
from kplot.utils.style import _style, _DIM, _BOLD, _CYAN


YE_AVG_RATE_FLOOR = 1e-3


# =============================================================
# Helpers.
# =============================================================
def cumulative(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """
  Cumulative trapezoidal integral of a rate.

  Parameters:
  arr (np.ndarray): Columns time | rate.

  Returns:
  (time, integral) at the right edge of each step.
  """
  t = arr[:, 0]; r = arr[:, 1]; dt = np.diff(t)
  return t[1:], np.cumsum(0.5 * (r[:-1] + r[1:]) * dt)


def mask_by_rate(avg: np.ndarray, rate: np.ndarray, floor: float = YE_AVG_RATE_FLOOR) -> np.ndarray:
  """
  Blank a mass-weighted average where its weight has run out.

  Parameters:
  avg (np.ndarray): Columns time | average.
  rate (np.ndarray): Columns time | rate, on the same time grid.
  floor (float): Keep the average where rate >= floor * max(rate).

  Returns:
  The average, NaN where the rate is too small.
  """
  if avg.shape[0] != rate.shape[0]:
    raise ValueError(f"average has {avg.shape[0]} samples but the rate has "
                     f"{rate.shape[0]}; they must share a time grid")

  peak = np.max(rate[:, 1])
  out = np.where(rate[:, 1] >= floor * peak, avg[:, 1], np.nan)

  return out


_POYNTING_WORKER_DATA = None


def _init_poynting_worker(flux_ang: np.ndarray, sel: np.ndarray, x: np.ndarray, y: np.ndarray,
                          z: np.ndarray, r: float, cmap: Colormap, norm: Normalize,
                          cb_ticks: list[float], odir: str, stride: int) -> None:
  """
  Store the shared data of the Poynting frame workers.

  Parameters:
  flux_ang (np.ndarray): dL/dOmega maps, (Nt, Nphi, Ntheta).
  sel (np.ndarray): Theta indices of the upper half-sphere.
  x, y, z (np.ndarray): Closed surface grid.
  r (float): Plot radius.
  cmap (Colormap): Colormap.
  norm (Normalize): Colorbar norm.
  cb_ticks (list[float]): Colorbar ticks.
  odir (str): Output directory of the frames.
  stride (int): Frame stride, used to number the frames.

  Returns:
  None.
  """
  global _POYNTING_WORKER_DATA
  _POYNTING_WORKER_DATA = dict(flux_ang=flux_ang, sel=sel, x=x, y=y, z=z, r=r,
                                cmap=cmap, norm=norm, cb_ticks=cb_ticks,
                                odir=odir, stride=stride)


def _render_poynting_frame(task: tuple[int, float]) -> None:
  """
  Render one 3D Poynting flux frame.

  Parameters:
  task (tuple): (snapshot index, t - t_merger [ms]).

  Returns:
  None.
  """
  from matplotlib.ticker import FuncFormatter
  from matplotlib import cm

  i, t_val = task
  d = _POYNTING_WORKER_DATA

  L = -np.asarray(d['flux_ang'][i])[:, d['sel']] * CODE_POWER_CGS
  L = np.vstack([L, L[:1]])

  fig = plt.figure(figsize=(8, 7))
  ax = fig.add_subplot(111, projection='3d')
  ax.plot_surface(d['x'], d['y'], d['z'], rstride=1, cstride=1,
                  facecolors=d['cmap'](d['norm'](L)), shade=False,
                  linewidth=0, antialiased=False)

  r = d['r']
  ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(0, r)
  ax.set_box_aspect((2, 2, 1))
  ax.view_init(elev=25, azim=-60)
  ax.set_axis_off()
  ax.set_title(r"$t-t_{\mathrm{merger}} = %.2f$ ms" % t_val)

  def cb_fmt(v: float, pos: int) -> str:
    """
    Colorbar tick label +-10^n.

    Parameters:
    v (float): Tick value.
    pos (int): Tick position (unused).

    Returns:
    The label.
    """
    if v == 0:
      return '0'
    return r'$%s10^{%d}$' % ('-' if v < 0 else '', round(np.log10(abs(v))))

  sm = cm.ScalarMappable(norm=d['norm'], cmap=d['cmap'])
  sm.set_array([])
  cb = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.0, ticks=d['cb_ticks'],
                      format=FuncFormatter(cb_fmt))
  cb.minorticks_off()
  cb.set_label(r"erg/s/sr")

  fig.tight_layout()
  fig.savefig('%s/poynt_sphere_%05d.png' % (d['odir'], int(i / d['stride'])), dpi=150)
  plt.close(fig)
  print(f"  {_style('$', _DIM)} Processed Poynting frame: {_style(i, _BOLD)}")


# =============================================================
# Ejecta.
# =============================================================
def plot_ejecta(adir: str, t_ms: Callable[[np.ndarray], np.ndarray], radius: float,
                poynting: bool, ye_evo: bool, ye_theta_evo: bool, nprocs: int = 1,
                vinf_evo: bool = False, vinf_theta_evo: bool = False) -> None:
  """
  Plot the ejecta rates, cumulative mass, mean Y_e and histograms (fig_ejecta.png),
  and optionally the Poynting and Y_e evolution figures.

  Parameters:
  adir (str): Analysis directory; the figures go there too.
  t_ms (callable): Converts the time [M_sun] to the plotted time [ms].
  radius (float): Extraction radius [M_sun] (for titles).
  poynting (bool): Also plot the Poynting flux.
  ye_evo (bool): Also plot the Y_e evolution from the per-iteration output.
  ye_theta_evo (bool): Also plot the Y_e - theta histograms.
  nprocs (int): Worker processes for the Poynting frames.
  vinf_evo (bool): Also plot the v_inf evolution from the per-iteration output.
  vinf_theta_evo (bool): Also plot the v_inf - theta histograms.

  Returns:
  None.
  """
  def load(f: str) -> np.ndarray:
    """
    Load a .txt output of adir.

    Parameters:
    f (str): File name.

    Returns:
    The data.
    """
    return np.loadtxt(os.path.join(adir, f))

  Mej_rate_geo = load('Mej_rate_geo.txt')
  Mej_rate_Ber = load('Mej_rate_Ber.txt')
  Mej_vinf_geo = load('Mej_vinf_geo.txt')
  Mej_vinf_Ber = load('Mej_vinf_Ber.txt')
  rhoej_geo    = load('rhoej_theta_geo.txt')
  rhoej_Ber    = load('rhoej_theta_Ber.txt')
  Ye_avg_geo   = load('Ye_avg_geo.txt')
  Ye_avg_Ber   = load('Ye_avg_Ber.txt')
  Mej_Ye_geo   = load('Mej_Ye_geo.txt')
  Mej_Ye_Ber   = load('Mej_Ye_Ber.txt')

  # Ye - Theta histograms
  Ye_centers   = load('Ye_centers.txt')
  Thet_centers = load('theta_centers_2d.txt')
  Ye_theta_Ber = np.load(os.path.join(adir, 'Mej_Ye_theta_Ber.npy'))
  Ye_theta_geo = np.load(os.path.join(adir, 'Mej_Ye_theta_geo.npy'))

  t_geo_cum, Mej_geo_cum = cumulative(Mej_rate_geo)
  t_Ber_cum, Mej_Ber_cum = cumulative(Mej_rate_Ber)

  fig, axes = plt.subplots(2, 3, figsize=(15, 8))

  ax = axes[0, 0]
  ax.plot(t_ms(Mej_rate_geo[:, 0]), Mej_rate_geo[:, 1] / MSUN_TO_MS * 1e3, color='tab:blue', label='geodesic', lw=1.2)
  ax.plot(t_ms(Mej_rate_Ber[:, 0]), Mej_rate_Ber[:, 1] / MSUN_TO_MS * 1e3, color='tab:orange', ls='--', label='Bernoulli', lw=1.2)
  ax.set_xlabel(r'$t - t_\mathrm{merger}$ [ms]'); ax.set_ylabel(r'$\dot{M}_\mathrm{ej}$  [$10^{-3}M_\odot\,\mathrm{ms}^{-1}$]')
  ax.legend(fontsize=9, frameon=False); ax.set_xlim(left=0, right=np.max(t_ms(Mej_rate_geo[:, 0])))
  ax.set_title('Mass ejection rate')

  ax = axes[0, 1]
  ax.plot(t_ms(t_geo_cum), Mej_geo_cum * 1e3, color='tab:blue', label='geodesic', lw=1.2)
  ax.plot(t_ms(t_Ber_cum), Mej_Ber_cum * 1e3, color='tab:orange', ls='--', label='Bernoulli', lw=1.2)
  ax.set_xlabel(r'$t - t_\mathrm{merger}$ [ms]'); ax.set_ylabel(r'$M_\mathrm{ej}$  [$10^{-3}M_\odot$]')
  ax.set_xlim(left=0, right=np.max(t_ms(t_geo_cum))); ax.set_title('Cumulative ejecta mass')

  ax = axes[0, 2]
  ye_geo = mask_by_rate(Ye_avg_geo, Mej_rate_geo)
  ye_Ber = mask_by_rate(Ye_avg_Ber, Mej_rate_Ber)
  ax.plot(t_ms(Ye_avg_geo[:, 0]), ye_geo, color='tab:blue', label='geodesic', lw=1.2)
  ax.plot(t_ms(Ye_avg_Ber[:, 0]), ye_Ber, color='tab:orange', ls='--', label='Bernoulli', lw=1.2)
  ax.axhline(0.5, color='gray', ls=':', lw=0.8)
  ax.set_xlabel(r'$t - t_\mathrm{merger}$ [ms]'); ax.set_ylabel(r'$\langle Y_e \rangle_\mathrm{ej}$')
  ax.set_xlim(left=0, right=np.max(t_ms(Mej_rate_geo[:, 0])))
  ax.set_ylim(0, max(0.1, 1.15 * np.nanmax([np.nanmax(ye_geo), np.nanmax(ye_Ber)])))
  ax.set_title(rf'Mass-weighted $\langle Y_e \rangle$ '
               rf'($\dot{{M}}_\mathrm{{ej}} > 10^{{{np.log10(YE_AVG_RATE_FLOOR):.0f}}}$ peak)')

  ax = axes[1, 0]
  dv = np.diff(Mej_vinf_geo[:, 0]); dv = np.append(dv, dv[-1])
  ax.step(Mej_vinf_geo[:, 0], Mej_vinf_geo[:, 1] / dv * 1e3, color='tab:blue', label='geodesic', lw=1.2, where='mid')
  ax.step(Mej_vinf_Ber[:, 0], Mej_vinf_Ber[:, 1] / dv * 1e3, color='tab:orange', ls='--', label='Bernoulli', lw=1.2, where='mid')
  ax.set_xlabel(r'$v_\infty$ [$c$]'); ax.set_ylabel(r'$dM_\mathrm{ej}/dv_\infty$  [$10^{-3}M_\odot\,c^{-1}$]')
  ax.set_xlim(0, 0.8); ax.set_title('Velocity distribution')

  ax = axes[1, 1]
  ax.plot(rhoej_geo[:, 0] * 180 / np.pi, rhoej_geo[:, 1] * 1e3, color='tab:blue', label='geodesic', lw=1.2)
  ax.plot(rhoej_Ber[:, 0] * 180 / np.pi, rhoej_Ber[:, 1] * 1e3, color='tab:orange', ls='--', label='Bernoulli', lw=1.2)
  ax.set_xlabel(r'$\theta$ [deg]'); ax.set_ylabel(r'$dM_\mathrm{ej}/d\theta$  [$10^{-3}M_\odot\,\mathrm{rad}^{-1}$]')
  ax.set_xlim(0, 180); ax.xaxis.set_major_locator(MultipleLocator(30))
  ax.set_title('Angular distribution')

  ax = axes[1, 2]
  dye = np.diff(Mej_Ye_geo[:, 0]); dye = np.append(dye, dye[-1])
  ax.step(Mej_Ye_geo[:, 0], Mej_Ye_geo[:, 1] / dye * 1e3, color='tab:blue', label='geodesic', lw=1.2, where='mid')
  ax.step(Mej_Ye_Ber[:, 0], Mej_Ye_Ber[:, 1] / dye * 1e3, color='tab:orange', ls='--', label='Bernoulli', lw=1.2, where='mid')
  ax.axvline(0.5, color='gray', ls=':', lw=0.8)
  ax.set_xlabel(r'$Y_e$'); ax.set_ylabel(r'$dM_\mathrm{ej}/dY_e$  [$10^{-3}M_\odot$]')
  ax.set_xlim(0, 0.6); ax.set_title(r'$Y_e$ distribution')

  props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
  fig.text(0.01, 0.99, f'R = {radius:g} $M_\\odot$', fontsize=12,
          ha='left', verticalalignment='top', bbox=props)

  fig.tight_layout()
  out = os.path.join(adir, 'fig_ejecta.png')
  fig.savefig(out, dpi=150, bbox_inches='tight')
  print(f'  {_style("$", _DIM)} Saved {_style(out, _CYAN)}')

  # Check whether per-iteration output present.
  if ye_evo:
    if os.path.exists(os.path.join(adir, 'iteration')):
      print(f"  {_style('$', _DIM)} Per-iteration output found. Making Ye plots...")
      plot_ye_evolution(adir, t_ms, radius)
    else:
      print(f"  {_style('$', _DIM)} Skipping per-iteration output; not found.")

  # Poynting flux
  if poynting:
    print(f"  {_style('$', _DIM)} Processing Poynting flux...")
    plot_poynting(adir, t_ms, radius, nprocs)

  # Ye-Theta histogram
  if ye_theta_evo:
    print(f"  {_style('$', _DIM)} Processing Ye-theta evolution...")
    plot_ye_theta(adir, radius, Ye_centers, Thet_centers, Ye_theta_Ber, Ye_theta_geo)
    plot_ye_theta_evolution(adir, radius, Ye_centers, Thet_centers, t_ms)

  # v_inf evolution and v_inf - theta histograms
  if vinf_evo:
    print(f"  {_style('$', _DIM)} Processing v_inf evolution...")
    plot_vinf_evolution(adir, t_ms, radius)
  if vinf_theta_evo:
    print(f"  {_style('$', _DIM)} Processing v_inf-theta evolution...")
    v_centers = load('vinf_centers.txt')
    plot_quantity_theta(adir, radius, v_centers, Thet_centers,
                        np.load(os.path.join(adir, 'Mej_vinf_theta_Ber.npy')),
                        np.load(os.path.join(adir, 'Mej_vinf_theta_geo.npy')),
                        r'$v_\infty$ [$c$]', (0.0, 1.0), 'fig_vinf_theta.png')
    plot_quantity_theta_evolution(adir, radius, v_centers, Thet_centers, t_ms,
                                  'Mej_vinf_theta', 'fig_vinf_theta', r'$v_\infty$ [$c$]',
                                  (0.0, 1.0), scale=1.0 / MSUN_TO_MS,
                                  cbar_label=RATE_CBAR_LABEL)


# =============================================================
# Poynting.
# =============================================================
def plot_poynting(adir: str, t_ms: Callable[[np.ndarray], np.ndarray], radius: float,
                  nprocs: int = 1) -> None:
  """
  Plot the Poynting flux over time and as 3D frames over the upper half-sphere.

  Parameters:
  adir (str): Analysis directory; the figures go there too.
  t_ms (callable): Converts the time [M_sun] to the plotted time [ms].
  radius (float): Extraction radius [M_sun].
  nprocs (int): Worker processes for the frames.

  Returns:
  None.
  """
  from matplotlib.colors import LinearSegmentedColormap, SymLogNorm

  # Read in the files
  flux     = np.loadtxt(os.path.join(adir, 'poynt_flux.txt'))
  flux_ang = np.load(os.path.join(adir, 'poynt_flux_map.npy'))
  phi      = np.loadtxt(os.path.join(adir, 'phi_centers_sph.txt'))
  theta    = np.loadtxt(os.path.join(adir, 'theta_centers_sph.txt'))
  t_map    = np.loadtxt(os.path.join(adir, 'time_sph.txt'))

  # Convert to mergertime reference
  t_map = t_ms(t_map)

  # Output directory
  odir = os.path.join(adir, 'poynt_sphere')
  os.makedirs(odir, exist_ok=True)

  # Prepare frames
  stride = 10 # HARDCODED
  frames = range(0, len(t_map), stride)

  # ------- AVG. FLUX -------
  mask     = np.where(flux[:,1] < 0)[0]
  flux_cgs = -flux[mask,1]*CODE_POWER_CGS
  t_flux   = t_ms(flux[:,0])

  fig, ax = plt.subplots(1,1,figsize=(8,4))
  ax.plot(t_flux[mask], flux_cgs, color='darkblue', linestyle='solid')
  ax.set_xlabel(r"$t-t_{\mathrm{merger}}$ [ms]")
  ax.set_ylabel(r"$-L_{\mathrm{poynt}}$ [erg/s]")
  ax.set_xlim(np.min(t_flux), np.max(t_flux))
  ax.set_ylim(bottom=np.min(flux_cgs))
  ax.set_yscale("log")

  fig.tight_layout()
  fig.savefig(os.path.join(odir,'poynt_flux.png'), dpi=150,
              bbox_inches='tight')
  plt.close(fig)

  # ------- FLUX ANGLES -------
  cmap = LinearSegmentedColormap.from_list('poynt', [
  (0.000, '#22e1f0'),
  (0.150, '#1f4fd8'),
  (0.400, '#9dc3e6'),
  (0.480, '#ffffff'),
  (0.520, '#ffffff'),
  (0.600, '#e6a0a0'),
  (0.850, '#cc0000'),
  (0.950, '#ff8c00'),
  (1.000, '#ffd21e'),
  ])

  # Select the upper half-sphere (theta runs from pi down to 0)
  sel = np.where(theta <= np.pi/2)[0]
  theta_h = theta[sel]

  # Repeat the first phi column so the surface closes instead of leaving a seam
  phi_c = np.append(phi, phi[0] + 2.0*np.pi)

  PHI, THETA = np.meshgrid(phi_c, theta_h, indexing='ij')
  r = radius
  x = r * np.sin(THETA) * np.cos(PHI)
  y = r * np.sin(THETA) * np.sin(PHI)
  z = r * np.cos(THETA)

  def dLdOmega(i: int) -> np.ndarray:
    """
    Outgoing Poynting flux per solid angle [erg/s/sr] on the closed north grid.

    Parameters:
    i (int): Snapshot index.

    Returns:
    The flux map.
    """
    L = -np.asarray(flux_ang[i])[:, sel] * CODE_POWER_CGS
    return np.vstack([L, L[:1]])

  # Full global range, symmetric about zero
  vmax = max(np.abs(dLdOmega(i)).max() for i in frames)
  decades = 6
  norm = SymLogNorm(linthresh=vmax/10**decades, vmin=-vmax, vmax=vmax, base=10)

  _top = int(np.floor(np.log10(vmax)))
  _bot = int(np.ceil(np.log10(norm.linthresh)))
  _exp = list(range(_bot, _top + 1))
  cb_ticks = [-10.0**e for e in reversed(_exp)] + [0.0] + [10.0**e for e in _exp]

  tasks = [(i, t_map[i]) for i in frames]

  if nprocs <= 1:
    _init_poynting_worker(flux_ang, sel, x, y, z, r, cmap, norm, cb_ticks, odir, stride)
    for task in tasks:
      _render_poynting_frame(task)
  else:
    with ProcessPoolExecutor(max_workers=nprocs, initializer=_init_poynting_worker,
                              initargs=(flux_ang, sel, x, y, z, r, cmap, norm,
                                        cb_ticks, odir, stride)) as ex:
      list(ex.map(_render_poynting_frame, tasks))


THETA_TICKS = [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi]
THETA_TICK_LABELS = [r'$0$', r'$\frac{\pi}{4}$', r'$\pi/2$', r'$\frac{3\pi}{4}$', r'$\pi$']
RATE_CBAR_LABEL = r'$dM/dt$  [$M_\odot\,\mathrm{ms}^{-1}$]'


def _radius_box(fig: plt.Figure, radius: float) -> None:
  """
  Add the extraction-radius label to the top-left corner of a figure.

  Parameters:
  fig (plt.Figure): Figure.
  radius (float): Extraction radius [M_sun].

  Returns:
  None.
  """
  props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
  fig.text(0.01, 0.99, f'R = {radius:g} $M_\\odot$', fontsize=12,
          ha='left', verticalalignment='top', bbox=props)


def _theta_map_pair(H_Ber: np.ndarray, H_geo: np.ndarray, x_centers: np.ndarray,
                    thet_centers: np.ndarray, norm: Normalize, xlabel: str,
                    xlim: tuple[float, float], cbar_label: str) -> plt.Figure:
  """
  Two-panel (Bernoulli, geodesic) map of a quantity-vs-theta histogram.
  Empty cells are left blank.

  Parameters:
  H_Ber, H_geo (np.ndarray): Histograms, shape (Nx, Ntheta).
  x_centers (np.ndarray): Bin centers of the quantity.
  thet_centers (np.ndarray): Theta bin centers [rad].
  norm (Normalize): Color normalization shared by both panels.
  xlabel (str): Label of the quantity axis.
  xlim (tuple): Range of the quantity axis.
  cbar_label (str): Color-bar label.

  Returns:
  The figure.
  """
  fig, ax = plt.subplots(1, 2, figsize=(15, 6))
  mesh = None
  for axi, H, title in ((ax[0], H_Ber, 'Bernoulli'), (ax[1], H_geo, 'Geodesic')):
    mesh = axi.pcolormesh(x_centers, thet_centers, np.ma.masked_less_equal(H.T, 0.0),
                          cmap='viridis', norm=norm)
    axi.set_xlabel(xlabel)
    axi.set_title(title)
    axi.set_xlim(*xlim)
    axi.set_ylim(0.0, np.pi)
    axi.set_yticks(THETA_TICKS)
    axi.set_yticklabels(THETA_TICK_LABELS)
  ax[0].set_ylabel(r'$\theta$')
  fig.tight_layout()
  cbar = fig.colorbar(mesh, ax=ax, pad=0.01, label=cbar_label)
  cbar.ax.set_ylabel(cbar_label)
  return fig


def plot_quantity_theta(adir: str, radius: float, x_centers: np.ndarray,
                        thet_centers: np.ndarray, H_Ber: np.ndarray, H_geo: np.ndarray,
                        xlabel: str, xlim: tuple[float, float], out_name: str) -> None:
  """
  Plot the time-integrated quantity - theta histograms weighted by ejecta mass.

  Parameters:
  adir (str): Analysis directory; the figure goes there too.
  radius (float): Extraction radius [M_sun].
  x_centers (np.ndarray): Bin centers of the quantity.
  thet_centers (np.ndarray): Theta bin centers [rad].
  H_Ber, H_geo (np.ndarray): Bernoulli / geodesic histograms, shape (Nx, Ntheta).
  xlabel (str): Label of the quantity axis.
  xlim (tuple): Range of the quantity axis.
  out_name (str): Output file name inside adir.

  Returns:
  None.
  """
  from matplotlib.colors import LogNorm

  vmax = max(H_Ber.max(), H_geo.max())
  if vmax <= 0:
    print(f'  {_style("$", _DIM)} Empty histogram; skipping {_style(out_name, _BOLD)}.')
    return
  fig = _theta_map_pair(H_Ber, H_geo, x_centers, thet_centers,
                        LogNorm(vmin=vmax / 1e5, vmax=vmax), xlabel, xlim,
                        r'$M$  [$M_\odot$]')
  _radius_box(fig, radius)
  out = os.path.join(adir, out_name)
  fig.savefig(out, dpi=150, bbox_inches='tight')
  plt.close(fig)
  print(f'  {_style("$", _DIM)} Saved {_style(out, _CYAN)}')


def plot_quantity_theta_evolution(adir: str, radius: float, x_centers: np.ndarray,
                                  thet_centers: np.ndarray,
                                  t_ms: Callable[[np.ndarray], np.ndarray], subdir: str,
                                  frame_prefix: str, xlabel: str, xlim: tuple[float, float],
                                  scale: float = 1.0,
                                  cbar_label: str = r'$M$  [$M_\odot$]') -> None:
  """
  One frame per snapshot of the quantity - theta histogram, from the per-iteration
  files <adir>/iteration/<subdir>/<name>_<crit>_<time>.npy.

  Parameters:
  adir (str): Analysis directory.
  radius (float): Extraction radius [M_sun].
  x_centers (np.ndarray): Bin centers of the quantity.
  thet_centers (np.ndarray): Theta bin centers [rad].
  t_ms (callable): Converts the time [M_sun] to the plotted time [ms].
  subdir (str): Per-iteration subdirectory; the frames go there too.
  frame_prefix (str): Frame file name prefix (<prefix>_<i>.png).
  xlabel (str): Label of the quantity axis.
  xlim (tuple): Range of the quantity axis.
  scale (float): Factor applied to the stored values before plotting.
  cbar_label (str): Color-bar label.

  Returns:
  None.
  """
  from matplotlib.colors import LogNorm

  idir = os.path.join(adir, 'iteration', subdir)
  if not os.path.isdir(idir):
    print(f'  {_style("$", _DIM)} {_style(idir, _CYAN)} not found; skipping.')
    return

  # Filenames look like <name>_<crit>_<time>.npy.
  per_crit = {'Ber': {}, 'geo': {}}
  for f in os.listdir(idir):
    if not f.endswith('.npy'):
      continue
    stem = f.split('.')[0].split('_')
    if stem[-2] not in per_crit:
      raise ValueError(f'Wrong criterion encountered in {f}!')
    per_crit[stem[-2]][int(stem[-1])] = f
  times = sorted(set(per_crit['Ber']) & set(per_crit['geo']))
  if not times:
    print(f'  {_style("$", _DIM)} No per-iteration histograms in {_style(idir, _CYAN)}.')
    return

  data = {c: [np.load(os.path.join(idir, per_crit[c][t])) * scale for t in times]
          for c in per_crit}
  vmax = max(max(h.max() for h in data[c]) for c in data)
  if vmax <= 0:
    print(f'  {_style("$", _DIM)} All per-iteration histograms are empty; skipping.')
    return
  norm = LogNorm(vmin=vmax / 1e5, vmax=vmax)

  for i, time in enumerate(times):
    if i % 100 == 0:
      print(f'  {_style("$", _DIM)} Frame {_style(i, _BOLD)} / {_style(len(times), _BOLD)} complete...')
    fig = _theta_map_pair(data['Ber'][i], data['geo'][i], x_centers, thet_centers,
                          norm, xlabel, xlim, cbar_label)
    fig.suptitle(f"$T - T_{{merger}}$ = {t_ms(time):.2f}ms")
    _radius_box(fig, radius)
    out = os.path.join(idir, f'{frame_prefix}_{i:05d}.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_ye_theta_evolution(adir: str, radius: float, Ye_centers: np.ndarray,
                            Thet_centers: np.ndarray,
                            t_ms: Callable[[np.ndarray], np.ndarray]) -> None:
  """
  Plot the Ye - Theta histogram evolution with the weights being the ejecta mass.

  Parameters:
  adir (str): Analysis directory; the figures go there too.
  radius (float): Extraction radius [M_sun].
  Ye_centers (np.ndarray): Y_e bin centers.
  Thet_centers (np.ndarray): Theta bin centers.
  t_ms (callable): Converts the time [M_sun] to the plotted time [ms].

  Returns:
  None.
  """
  plot_quantity_theta_evolution(adir, radius, Ye_centers, Thet_centers, t_ms,
                                'Mej_Ye_theta', 'fig_ye_theta', r'$Y_e$', (0.0, 0.5))


def plot_ye_theta(adir: str, radius: float, Ye_centers: np.ndarray, Thet_centers: np.ndarray,
                  Ye_theta_Ber: np.ndarray, Ye_theta_geo: np.ndarray) -> None:
  """
  Plot the Ye - Theta histograms with the weights being the ejecta mass.

  Parameters:
  adir (str): Analysis directory; the figure goes there too.
  radius (float): Extraction radius [M_sun].
  Ye_centers (np.ndarray): Y_e bin centers.
  Thet_centers (np.ndarray): Theta bin centers.
  Ye_theta_Ber (np.ndarray): Bernoulli histogram.
  Ye_theta_geo (np.ndarray): Geodesic histogram.

  Returns:
  None.
  """
  plot_quantity_theta(adir, radius, Ye_centers, Thet_centers, Ye_theta_Ber, Ye_theta_geo,
                      r'$Y_e$', (0.0, 0.5), 'fig_ye_theta.png')


def edges_from_centers(centers: np.ndarray) -> np.ndarray:
  """
  Cell edges bracketing 1D bin centers (midpoints, extrapolated ends).

  Parameters:
  centers (np.ndarray): Bin centers.

  Returns:
  The bin edges.
  """
  centers = np.asarray(centers, dtype=float)
  mids = 0.5 * (centers[:-1] + centers[1:])
  first = centers[0] - (mids[0] - centers[0])
  last = centers[-1] + (centers[-1] - mids[-1])
  return np.concatenate([[first], mids, [last]])


def plot_quantity_evolution(adir: str, t_ms: Callable[[np.ndarray], np.ndarray],
                            radius: float, subdir: str, ylabel: str,
                            ylim: tuple[float, float], out_name: str, scale: float = 1.0,
                            cbar_label: str = r'$M$  [$M_\odot$]') -> None:
  """
  Time-vs-quantity maps of the per-bin ejecta, one panel per criterion, from the
  per-iteration histograms <adir>/iteration/<subdir>/<name>_<crit>_<time>.txt.
  Empty cells are left blank.

  Parameters:
  adir (str): Analysis directory; the figure goes there too.
  t_ms (callable): Converts the time [M_sun] to the plotted time [ms].
  radius (float): Extraction radius [M_sun].
  subdir (str): Per-iteration subdirectory.
  ylabel (str): Label of the quantity axis.
  ylim (tuple): Range of the quantity axis.
  out_name (str): Output file name inside adir.
  scale (float): Factor applied to the stored values before plotting.
  cbar_label (str): Color-bar label.

  Returns:
  None.
  """
  idir = os.path.join(adir, 'iteration', subdir)
  if not os.path.isdir(idir):
    print(f'  {_style("$", _DIM)} {_style(idir, _CYAN)} not found; skipping.')
    return

  # Group the per-iteration files by ejecta criterion, sorted in time.
  # Filenames look like ``Mej_Ye_geo_00500.txt`` -> criterion 'geo', time 500.
  per_crit = {}
  for fname in sorted(os.listdir(idir)):
    if not fname.endswith('.txt'):
      continue
    stem = fname.split('.')[0].split('_')
    criterion, time = stem[-2], int(stem[-1])
    per_crit.setdefault(criterion, []).append((time, fname))

  if not per_crit:
    print(f"  {_style('$', _DIM)} No per-iteration histograms to plot.")
    return

  labels = {'geo': 'Geodesic', 'Ber': 'Bernoulli'}
  criteria = sorted(per_crit)

  # Load every criterion into (Ntime, Nx) arrays sharing the quantity grid.
  data = {}
  x_centers = None
  vmax = 0.0
  for crit in criteria:
    entries = sorted(per_crit[crit])
    times = np.array([t for t, _ in entries], dtype=float)
    stack = np.array([np.loadtxt(os.path.join(idir, f)) for _, f in entries])
    if x_centers is None:
      x_centers = stack[0, :, 0]
    values = stack[:, :, 1] * scale              # (Ntime, Nx)
    data[crit] = (times, values)
    vmax = max(vmax, values.max())

  if vmax <= 0:
    print(f"  {_style('$', _DIM)} All per-iteration histograms are empty; skipping.")
    return

  from matplotlib.colors import LogNorm

  norm = LogNorm(vmin=vmax / 1e5, vmax=vmax)
  y_edges = edges_from_centers(x_centers)

  fig, axes = plt.subplots(1, 2, figsize=(15, 6),
                           sharex=True, sharey=True, squeeze=False)
  axes = axes[0]

  mesh = None
  for ax, crit in zip(axes, criteria):
    times, values = data[crit]
    x_edges = edges_from_centers(t_ms(times))

    # Blank out empty bins so they render white, as in the reference figure.
    masked = np.ma.masked_less_equal(values.T, 0.0)   # (Nx, Ntime)
    mesh = ax.pcolormesh(x_edges, y_edges, masked,
                         norm=norm, cmap='viridis', shading='flat')
    ax.set_xlabel(r'$t - t_\mathrm{merger}$ [ms]')
    ax.set_ylim(*ylim)
    ax.set_title(labels.get(crit, crit))
  axes[0].set_ylabel(ylabel)

  fig.tight_layout()

  cbar = fig.colorbar(mesh, ax=axes, pad=0.01, label=cbar_label)
  cbar.ax.set_ylabel(cbar_label)
  _radius_box(fig, radius)

  out = os.path.join(adir, out_name)
  fig.savefig(out, dpi=150, bbox_inches='tight')
  plt.close(fig)
  print(f'  {_style("$", _DIM)} Saved {_style(out, _CYAN)}')


def plot_ye_evolution(adir: str, t_ms: Callable[[np.ndarray], np.ndarray], radius: float) -> None:
  """
  Time-vs-Y_e maps of the per-bin ejected mass, one panel per criterion, from the
  per-iteration histograms <adir>/iteration/Mej_Ye/Mej_Ye_<crit>_<time>.txt.

  Parameters:
  adir (str): Analysis directory; the figure goes there too.
  t_ms (callable): Converts the time [M_sun] to the plotted time [ms].
  radius (float): Extraction radius [M_sun].

  Returns:
  None.
  """
  plot_quantity_evolution(adir, t_ms, radius, 'Mej_Ye', r'$Y_e$', (0, 0.5),
                          'fig_ejecta_ye_evolution.png')


def plot_vinf_evolution(adir: str, t_ms: Callable[[np.ndarray], np.ndarray],
                        radius: float) -> None:
  """
  Time-vs-v_inf maps of the per-bin ejection rate, one panel per criterion, from
  the per-iteration histograms <adir>/iteration/Mej_vinf/Mej_vinf_<crit>_<time>.txt.

  Parameters:
  adir (str): Analysis directory; the figure goes there too.
  t_ms (callable): Converts the time [M_sun] to the plotted time [ms].
  radius (float): Extraction radius [M_sun].

  Returns:
  None.
  """
  plot_quantity_evolution(adir, t_ms, radius, 'Mej_vinf', r'$v_\infty$ [$c$]', (0, 1),
                          'fig_ejecta_vinf_evolution.png', scale=1.0 / MSUN_TO_MS,
                          cbar_label=RATE_CBAR_LABEL)


# =============================================================
# Neutrinos.
# =============================================================
def plot_neutrino(adir: str, t_ms: Callable[[np.ndarray], np.ndarray], t_merger_ms: float,
                  nu_xlabel: str, nu_xlim: dict, radius: float) -> None:
  """
  Plot the neutrino luminosities and mean energies (fig_neutrino.png).

  Parameters:
  adir (str): Analysis directory; the figure goes there too.
  t_ms (callable): Converts the time [M_sun] to the plotted time [ms].
  t_merger_ms (float): Merger time on the plotted axis [ms].
  nu_xlabel (str): x-axis label.
  nu_xlim (dict): Keyword arguments of set_xlim.
  radius (float): Extraction radius [M_sun].

  Returns:
  None.
  """
  def load(f: str) -> np.ndarray:
    """
    Load a .txt output of adir.

    Parameters:
    f (str): File name.

    Returns:
    The data.
    """
    return np.loadtxt(os.path.join(adir, f))

  SPECIES  = ['nue', 'nua', 'nux', 'anux']
  SP_LABEL = [r'$\nu_e$', r'$\bar\nu_e$', r'$\nu_x$', r'$\bar\nu_x$']
  SP_COLOR = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
  Lnu  = {sp: load(f'Lnu_E_{sp}.txt') for sp in SPECIES}
  Ltot = load('Lnu_E_total.txt')
  Eav  = {sp: load(f'Eav_{sp}.txt')   for sp in SPECIES}

  # Two panels: (1) luminosity, log scale 1e51-3e54;  (2) mean energy, 0-60.
  fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

  ax = axes[0]
  ax.semilogy(t_ms(Ltot[:, 0]), Ltot[:, 1], color='black', lw=1.5, label='total')
  for sp, lab, col in zip(SPECIES, SP_LABEL, SP_COLOR):
    d = Lnu[sp]; ax.semilogy(t_ms(d[:, 0]), d[:, 1], color=col, label=lab, lw=1.0)
  ax.axvline(t_merger_ms, color='gray', ls='--', lw=0.8)
  ax.set_xlabel(nu_xlabel); ax.set_ylabel(r'$L_{\nu,E}$  [erg s$^{-1}$]')
  ax.set_ylim(1e51, 3e54)
  ax.set_xlim(0, np.max(t_ms(d[:, 0])))
  ax.legend(fontsize=9, ncol=2, frameon=False); ax.set_xlim(**nu_xlim)
  ax.set_title('Energy luminosity')

  ax = axes[1]
  for sp, lab, col in zip(SPECIES, SP_LABEL, SP_COLOR):
    d = Eav[sp]; ax.plot(t_ms(d[:, 0]), d[:, 1], color=col, label=lab, lw=1.2)
  ax.axvline(t_merger_ms, color='gray', ls='--', lw=0.8)
  ax.set_xlabel(nu_xlabel); ax.set_ylabel(r'$\langle\varepsilon_\nu\rangle$  [MeV]')
  ax.set_ylim(0, 60)
  ax.set_xlim(0, np.max(t_ms(d[:, 0])))
  ax.legend(fontsize=9, ncol=2, frameon=False); ax.set_xlim(**nu_xlim)
  ax.set_title('Mean neutrino energy')

  props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
  fig.text(0.01, 0.99, f'R = {radius:g} $M_\\odot$', fontsize=12,
          ha='left', verticalalignment='top', bbox=props)

  fig.tight_layout()
  out = os.path.join(adir, 'fig_neutrino.png')
  fig.savefig(out, dpi=150, bbox_inches='tight')
  print(f'  {_style("$", _DIM)} Saved {_style(out, _CYAN)}')


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  Command-line entry point of the sphere plots.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  None.
  """
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--output-dir", required=True,
                      help="Directory holding the analysis .txt outputs.")
  parser.add_argument("--t-merger", type=float, required=True,
                      help="Merger time [M_sun] (from merger_time.txt).")
  parser.add_argument("--radius", type=float, default=300.0,
                      help="SPH extraction radius (for plot titles). Default: 300.")
  parser.add_argument("--from-merger", action="store_true",
                      help="Use t - t_merger [ms] as the neutrino x-axis (xlim left=0) "
                           "instead of absolute time.")
  parser.add_argument("--no-ejecta", action="store_true", help="Skip the ejecta figure.")
  parser.add_argument("--no-neutrino", action="store_true", help="Skip the neutrino figure.")
  parser.add_argument("--poynting", action="store_true", help="Make Poynting flux analysis.")
  parser.add_argument("--nprocs", type=int, default=1,
                      help="Worker processes for rendering Poynting-flux frames. Default: 1.")
  parser.add_argument("--ye-evo", action="store_true", help="Make Ye evolution analysis.")
  parser.add_argument("--ye-theta-evo", action="store_true", help="Make Ye-theta-evolution analysis.")
  parser.add_argument("--vinf-evo", action="store_true",
                      help="Make v_inf evolution map (needs per-iteration output).")
  parser.add_argument("--vinf-theta-evo", action="store_true",
                      help="Make v_inf-theta map and per-iteration frames.")
  args = parser.parse_args(argv)

  adir = args.output_dir
  t_merger = args.t_merger

  def t_ms_merger(t: np.ndarray) -> np.ndarray:
    """
    Time relative to merger.

    Parameters:
    t (np.ndarray): Time [M_sun].

    Returns:
    t - t_merger [ms].
    """
    return (t - t_merger) * MSUN_TO_MS

  if args.from_merger:
    nu_t_ms = t_ms_merger
    nu_xlabel = r'$t - t_\mathrm{merger}$ [ms]'
    nu_xlim = {'left': 0}
    t_merger_ms = 0.0
  else:
    def nu_t_ms(t: np.ndarray) -> np.ndarray:
      """
      Absolute time.

      Parameters:
      t (np.ndarray): Time [M_sun].

      Returns:
      t [ms].
      """
      return t * MSUN_TO_MS
    nu_xlabel = r'$t$ [ms]'
    nu_xlim = {}
    t_merger_ms = t_merger * MSUN_TO_MS

  if not args.no_ejecta:
    plot_ejecta(adir, t_ms_merger, args.radius, args.poynting,
                args.ye_evo, args.ye_theta_evo, args.nprocs,
                vinf_evo=args.vinf_evo, vinf_theta_evo=args.vinf_theta_evo)
  if not args.no_neutrino:
    plot_neutrino(adir, nu_t_ms, t_merger_ms, nu_xlabel, nu_xlim, args.radius)


if __name__ == "__main__":
  main()
