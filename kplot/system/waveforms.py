"""Utility for waveform analysis."""

# =============================================================
# Modules.
# =============================================================
# Import necessary standard libaries.
import argparse
from pathlib import Path

# Import necessary third-party libraries.
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from watpy.wave.gwutils import ret_time
from watpy.wave.gwutils import fixed_freq_int_2
from watpy.wave.gwutils import fixed_freq_int_1
from watpy.utils.num import diff1
from scipy.integrate import cumulative_trapezoid

# KPlot utility.
from kplot.utils.catalog import load_file_segments
from kplot.utils.constants import CLIGHT_KMS
from kplot.utils.plotting import STYLE
from kplot.utils.style import _style, _DIM, _CYAN


# =============================================================
# AthenaK file templates.
# =============================================================
# AthenaK file name (CHANGE if code changes convention).
WAVEFORM_FILE = "waveforms/rpsi4_{part}_{radius}.txt"


# =============================================================
# Waveform class.
# =============================================================
# Define the waveform reader class.
class Waveform:
  """
  A class to handle waveform data from AthenaK output files.
  """

  def __init__(self, simpath: str, radius: float, Mass: float | None = None,
               Omega: float | None = None,
               batchtools: bool = True) -> None:
    """
    Initialize the Waveform class with the path to the waveform files.

    Parameters:
    simpath       (str): The path to the simulation directory.
    radius      (float): Radius for the extraction.
    Mass        (float): Mass of the binary.
    Omega       (float): Orbital angular frequency.
    batchtools   (bool): Whether batchtools segments are used.
    """
    self.simpath       = simpath
    self.batchtools    = batchtools
    self.prefix        = Path(simpath).resolve().name

    # Binary-specific parameters.
    self.radius        = int(round(float(radius)))
    self.radius_key    = f"{self.radius:04d}"
    self.Mass          = Mass
    self.Omega         = Omega

    # Waveform-specific data.
    self.psi4_data     = None
    self.load_psi4_data()

    self.strain_data   = None
    self.strain_dot    = None
    self.mom_flux      = None
    self.t_merger      = None

    # Kick intrinsic parameters. Computed downstream.
    self.vxy           = None
    self.vkick         = None
    self.v0            = None


  @staticmethod
  def _read_psi4_file(path: str) -> dict:
    """Read one rpsi4 file into a {mode: data} dict."""
    with open(path) as f:
      header = [h.split(":")[1] for h in f.readline().lstrip("#").split()]
      rows   = [l for l in f if not l.startswith("#") and len(l.split()) >= len(header)]
    data = np.loadtxt(rows, usecols=range(len(header)), ndmin=2)
    return {name: data[:,i] for i, name in enumerate(header)}

  
  def load_psi4_data(self) -> None:
    """Load the psi4 data at extraction radius into self.psi4_data (None if missing)."""
    parts = {}
    for part in ("real", "imag"):
      name = WAVEFORM_FILE.format(part=part, radius=self.radius_key)
      parts[part] = load_file_segments(self.simpath, name, self._read_psi4_file, self.batchtools)
    
    if parts["real"] is None or parts["imag"] is None:
      self.psi4_data = None
      return

    # Keep overlapping times.
    time, i_re, i_im = np.intersect1d(parts["real"].pop("time"), parts["imag"].pop("time"),
                                      return_indices=True)
    if time.size < 2:
      print(f"  {_style('$', _DIM)} Skipping waveform: fewer than two samples!")
      return

    self.psi4_data = {self.radius_key: {
      "time": time,
      "real": {mode: v[i_re] for mode, v in parts["real"].items()},
      "imag": {mode: v[i_im] for mode, v in parts["imag"].items()},
    }}


  def retarded_time(self) -> None:
    """
    Replace the time column in psi4_data with the retarded time on a
    Schwarzschild background in isotropic coordinates.

    Returns:
    None.
    """
    if self.psi4_data is None:
      raise ValueError("Waveform data not loaded. Call load_psi4_data() first.")

    time_exists = any(
      "time" in self.psi4_data[radius]
      for radius in self.psi4_data.keys()
    )

    if not time_exists:
      raise ValueError(f"Time data not found for any extraction radius.")

    r = self.radius
    M = self.Mass
    if (r == 1.0 or r == -1.0):
      rs = 0.0 # for the case, when r = -1 (extrapolated at infinity)
    else:
      r_areal = r * (1 + M / (2 * r))**2
      rs = r_areal + 2 * M * np.log(r_areal / (2 * M) - 1)

    for radius in self.psi4_data.keys():
      if "time" in self.psi4_data[radius]:
        self.psi4_data[radius]["time"] -= rs


  def merger_time(self) -> None:
    """
    Compute the merger time [M_sun] from the peak of the (2,2) mode and store
    it in self.t_merger.

    Returns:
    None.
    """
    if self.psi4_data is None:
      raise SystemExit("Load psi4 data first with load_psi4_data()!")

    rstr = self.radius_key
    amp2 = self.psi4_data[rstr]['real']['22']**2 + self.psi4_data[rstr]['imag']['22']**2

    # Ignore junk radiation.
    time   = self.psi4_data[rstr]['time']
    amp2   = np.where(time > self.radius + 200.0, amp2, 0.0)
    i_peak = int(np.argmax(amp2))

    # Check whether signal has decayed after peak.
    if amp2[-1] > 0.1 * amp2[i_peak] or amp2[i_peak] == 0.0:
      print(f"  {_style('$', _DIM)} No merger found in the waveform yet!")
      self.t_merger = None
      return
    t_merger = float(time[i_peak])
    self.t_merger = t_merger


  def write_merger_time(self, path: str | Path) -> None:
    """
    Write self.t_merger [M_sun] to path; without a merger the file only holds
    comment lines.

    Parameters:
    path (str): Output file.

    Returns:
    None.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
      f.write("# Merger time from max |psi4_22|^2 (real^2 + imag^2) of the (2,2) mode\n")
      f.write(f"# GW extraction radius = {self.radius:g}\n")
      if self.t_merger is None:
        f.write("# No merger found\n")
      else:
        f.write("# t_merger [M_sun]\n")
        f.write(f"{self.t_merger:.6f}\n")
    print(f"  {_style('$', _DIM)} Wrote {_style(path, _CYAN)}...")


  # Some waveform utility.
  @staticmethod
  def phase(signal: np.ndarray) -> np.ndarray:
    """
    Get the phase of the strain of a signal.

    Parameters:
    signal (np.ndarray): (Re(psi4) + i*Im(psi4)) / M, with M the total
                         gravitational mass of the system.

    Returns:
    Unwrapped phase.
    """
    return -np.unwrap(np.angle(signal))


  # Taken from watpy wave/wave.py.
  @staticmethod
  def amplitude(signal: np.ndarray) -> np.ndarray:
    """
    Get the amplitude of the strain of a signal.

    Parameters:
    signal (np.ndarray): (Re(psi4) + i*Im(psi4)) / M, with M the total
                         gravitational mass of the system.

    Returns:
    Amplitude.
    """
    return np.abs(signal)


  @staticmethod
  def phi_dot(time: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """
    Get the angular frequency of the signal.

    Parameters:
    time (np.ndarray): Retarded time.
    signal (np.ndarray): (Re(psi4) + i*Im(psi4)) / M, with M the total
                         gravitational mass of the system.

    Returns:
    Angular frequency.
    """
    phase_to_diff = Waveform.phase(signal)
    return diff1(time, phase_to_diff, pad=True)


  # Compute the strain and frequency.
  def strain(self, mode_key: str = '22', cutoff: float | None = None) -> None:
    """
    Compute the strain and the frequency from the real and imaginary
    part of psi4 and store them in self.strain_data.

    Parameters:
    mode_key (str): Which mode, e.g. '22' by default.
    cutoff (float): FFI cutoff frequency nu_0. Defaults to Omega/pi.

    Returns:
    None.
    """
    # Parameters
    Omega  = self.Omega
    Mass   = self.Mass
    radius = self.radius

    # Cutoff-frequency.
    f0 = Omega / np.pi if cutoff is None else cutoff
    strain_data = {}

    # Psi4 data.
    time    = self.psi4_data[self.radius_key]['time']
    Rerpsi4 = self.psi4_data[self.radius_key]['real'][mode_key]
    Imrpsi4 = self.psi4_data[self.radius_key]['imag'][mode_key]

    # Compute rpsi4, the retarded time and strain.
    rpsi4 = (Rerpsi4 + 1j * Imrpsi4) / Mass
    u = ret_time(time, radius, Mass)
    h = fixed_freq_int_2(rpsi4, cutoff=f0, dt=time[1]-time[0])

    strain_data["Amplitude"] = self.amplitude(h)
    strain_data["Phase"]     = self.phase(h)
    strain_data["Strain"]    = h
    strain_data["Momega"]    = Mass * self.phi_dot(u,h)
    strain_data["Ret. time"] = u
    strain_data["Sim. time"] = time
    strain_data["Cutoff"]    = f0

    self.strain_data = strain_data


  # Plot the strain.
  @mpl.rc_context(STYLE)
  def plot_strain(self, output_dir: Path) -> None:
    """
    Plot the strain.

    Parameters:
    output_dir (str): Output directory to store the plot.

    Returns:
    None.
    """
    if self.psi4_data is None:
      print(f"  {_style('$', _DIM)} Skipping waveform plot: no data!")
      return

    # Load the strain.
    self.strain()
    self.merger_time()

    # Amplitude and retarded time.
    amp = np.abs(self.strain_data['Strain'])
    u_wave = self.strain_data['Ret. time']

    fig, ax = plt.subplots(1, 1, figsize=(10,5))
    ax.plot(u_wave, self.strain_data["Strain"].real, color='purple',
            linewidth=1.5)
    ax.plot(u_wave, amp, color='black', ls='solid', lw=1.0)
    ax.plot(u_wave, -amp, color='black', ls='solid', lw=1.0)
    ax.set_xlim(0.0, u_wave[-1] if self.t_merger is None else self.t_merger + 100.0)
    ax.set_xlabel(r'$u/M$')
    ax.set_ylabel(r'$\Re h_{22}/M$')

    wave_fig = output_dir / f"{self.prefix}_waveform_data_r{self.radius}.png"
    fig.tight_layout()
    plt.savefig(wave_fig, dpi=150)
    plt.close(fig)
    print(f"  {_style('$', _DIM)} Wrote {_style(wave_fig, _CYAN)}...")


  # Mode-coupling coefficients (https://arxiv.org/pdf/0912.1285).
  @staticmethod
  def _a(l: int, m: int) -> float:
    """
    Coefficient of Equ. (57).

    Parameters:
    l, m (int): Mode numbers.

    Returns:
    Coefficient value.
    """
    if (abs(m) > l) or (abs(m + 1) > l):
      return 0.0
    else:
      return np.sqrt((l - m) * (l + m + 1)) / (l * (l + 1))


  @staticmethod
  def _b(l: int, m: int) -> float:
    """
    Coefficient of Equ. (58).

    Parameters:
    l, m (int): Mode numbers.

    Returns:
    Coefficient value.
    """
    if (l < 2) or (abs(m) > l):
      return 0.0
    else:
      return 0.5 / l * np.sqrt((l - 2) * (l + 2) * (l + m) * (l + m - 1) \
                        / ((2 * l - 1) * (2 * l + 1)))


  @staticmethod
  def _c(l: int, m: int) -> float:
    """
    Coefficient of Equ. (59).

    Parameters:
    l, m (int): Mode numbers.

    Returns:
    Coefficient value.
    """
    return 2.0 * m / (l * (l + 1))


  @staticmethod
  def _d(l: int, m: int) -> float:
    """
    Coefficient of Equ. (60).

    Parameters:
    l, m (int): Mode numbers.

    Returns:
    Coefficient value.
    """
    if (l < 2) or (abs(m) > l):
      return 0.0
    else:
      return 1.0 / l * np.sqrt((l - 2) * (l + 2) * (l - m) * (l + m) \
                        / ((2 * l - 1) * (2 * l + 1)))


  # Compute dh_lm/du.
  def hdot(self, cutoff: float, lmax: int = 8) -> None:
    """
    Compute dh_lm/du for R*h_lm/M and store it per (l, m) in self.strain_dot.

    Parameters:
    cutoff (float): FFI cutoff frequency.
    lmax (int): Highest l included.

    Returns:
    None.
    """
    if self.psi4_data is None:
      raise ValueError("Psi4 data not loaded. Call load_psi4_data() first.")

    time = self.psi4_data[self.radius_key]['time']
    dt   = time[1] - time[0]
    out  = {}
    for name in self.psi4_data[self.radius_key]['real']:
      l, m = int(name[0]), int(name[1:])
      if l > lmax:
        continue
      rpsi4 = (self.psi4_data[self.radius_key]['real'][name] + 1j * self.psi4_data[self.radius_key]['imag'][name]) / self.Mass
      out[(l, m)] = fixed_freq_int_1(rpsi4, cutoff=cutoff, dt=dt)

    self.strain_dot = out


  # Compute the momentum flux.
  def momentum_flux(self, lmax: int = 8) -> None:
    """
    Eq. (12) of https://journals.aps.org/prd/pdf/10.1103/n7hg-cc2l written as Equ.(55)-(56) of
    https://arxiv.org/pdf/0912.1285. Stores [Px + iPy, Pz] in self.mom_flux.

    Parameters:
    lmax (int): Highest l included.

    Returns:
    None.
    """
    g = lambda l, m: self.strain_dot.get((l, m), 0.)
    Pxy, Pz = 0., 0.
    for l in range(2, lmax+1):
      for m in range(-l, l+1):
        hlm = g(l, m)
        if np.isscalar(hlm):
          continue
        Pxy = Pxy + hlm * (self._a(l,m)     * np.conj(g(l,m+1))
                         + self._b(l,-m)    * np.conj(g(l-1,m+1))
                         - self._b(l+1,m+1) * np.conj(g(l+1,m+1)))
        Pz  = Pz + hlm * (self._c(l,m)   * np.conj(g(l,m))
                        + self._d(l,m)   * np.conj(g(l-1,m))
                        + self._d(l+1,m) * np.conj(g(l+1,m)))

    self.mom_flux = [Pxy / (8 * np.pi), np.real(Pz) / (16 * np.pi)]


  # Compute the kick.
  @mpl.rc_context(STYLE)
  def compute_kick(self, output_dir: Path, insp_range: tuple = (0.5, 0.25),
                   cutoff: float | None = None) -> None:
    """
    Compute the kick based on Equs.(12)-(13) of https://journals.aps.org/prd/pdf/10.1103/n7hg-cc2l
    and store it in self.vkick, self.vxy and self.v0. Plots the hodograph and 
    writes the kick to file. Needs self.t_merger (use merger_time).

    Parameters:
    output_dir (str): Where to store the hodograph.
    insp_range (tuple): Window of the v0 correction in initial orbital periods:
                        starts insp_range[0] after u=0, ends insp_range[1] before merger.
    cutoff   (float): Used for the FFT of hdot.

    Returns:
    None.
    """
    if self.psi4_data is None or self.t_merger is None:
      print(f"  {_style('$', _DIM)} Skipping kick: no waveform data or no merger!")
      return

    # Compute hdot_lm.
    cut = self.Omega / np.pi if cutoff is None else cutoff
    self.hdot(cut)
    u_kick  = ret_time(self.psi4_data[self.radius_key]['time'], self.radius, self.Mass)
    u_merge = ret_time(self.t_merger, self.radius, self.Mass)

    # Compute the momentum flux.
    self.momentum_flux()
    Pxy, Pz = self.mom_flux

    # Compute the velocity components.
    v_xy = -self.Mass * cumulative_trapezoid(Pxy, u_kick, initial=0.) # complex: v_x + i v_y
    v_z  = -self.Mass * cumulative_trapezoid(Pz,  u_kick, initial=0.)

    # Integration constant v_0 (Equ. (24) / App. A.3.2).
    T_orb = 2 * np.pi / self.Omega
    u_min = insp_range[0] * T_orb
    u_max = u_merge - insp_range[1] * T_orb
    if u_max - u_min < 0.5 * T_orb:
      print(f"  {_style('$', _DIM)} Inspiral too short for the v0 correction: using v0 = 0!")
      v0 = 0.0
    else:
      v0 = -np.mean(v_xy[(u_kick > u_min) & (u_kick < u_max)])

    self.v0    = v0
    self.vxy   = v_xy + v0
    self.vkick = np.abs(self.vxy[-1]) * CLIGHT_KMS
    
    # Write the kick to file.
    v_raw = v_xy * CLIGHT_KMS
    v_cor = self.vxy * CLIGHT_KMS
    with open(output_dir / f"{self.prefix}_kick_r{self.radius}.txt", "w") as f:
      f.write(f"# GW kick [km/s], v0 window u = {u_min:.1f} - {u_max:.1f} M_sun"
              f"{' (too short: v0 = 0)' if v0 == 0.0 else ''}\n")
      f.write("# 1:v_kick 2:v_x 3:v_y 4:v_z 5:v_kick(v0=0)\n")
      f.write(f"{self.vkick:.3f} {v_cor[-1].real:.3f} {v_cor[-1].imag:.3f} "
              f"{v_z[-1] * CLIGHT_KMS:.3f} {np.abs(v_raw[-1]):.3f}\n")

    # Plot a hodograph.
    i_merge = np.argmin(np.abs(u_kick - u_merge))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))
    for v_h, col, ls, lab in ((v_raw, 'black',  'dashed', r'$v_0=0$'),
                              (v_cor, 'purple', 'solid',  r'$v_0\neq0$')):
      ax1.plot(v_h.real[:i_merge+1], v_h.imag[:i_merge+1],
                color=col, ls=ls, lw=0.8, label=lab)
      ax1.plot(v_h.real[i_merge:], v_h.imag[i_merge:],
                color=col, ls=ls, lw=0.8, alpha=0.3)
      ax1.plot(v_h.real[i_merge], v_h.imag[i_merge], marker='o', color=col, ms=3)
      ax1.plot(v_h.real[-1], v_h.imag[-1], marker='*', color=col, ms=10)
      ax2.plot(u_kick, np.abs(v_h), color=col, ls=ls, lw=0.8, label=lab)

    # The centre of the uncorrected spiral, i.e. the offset we are removing.
    ax1.plot(-self.v0.real * CLIGHT_KMS, -self.v0.imag * CLIGHT_KMS,
            marker='x', color='black', ms=7, ls='none', label='Spiral centre')
    ax1.axhline(0., color='grey', lw=0.4)
    ax1.axvline(0., color='grey', lw=0.4)
    ax1.set_aspect('equal')
    ax1.set_xlabel(r'$v_x\;[\mathrm{km\,s^{-1}}]$')
    ax1.set_ylabel(r'$v_y\;[\mathrm{km\,s^{-1}}]$')
    ax1.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0),
                ncol=3, columnspacing=1.2, handletextpad=0.4)

    # Magnitude against retarded time.
    ax2.axvline(u_merge, color='grey', lw=0.5, label='Merger')
    if v0 != 0.0:
      ax2.axvspan(u_min, u_max, color='grey', alpha=0.15, lw=0.5, label=r'$v_0$ window')
    ax2.set_xlim([0., u_merge + 200.])
    ax2.set_xlabel(r'$u\;[\mathrm{M}_\odot]$')
    ax2.set_ylabel(r'$|v|\;[\mathrm{km\,s^{-1}}]$')
    ax2.set_title(rf'$v^{{\rm GW}}_{{\rm kick}}={self.vkick:.1f}\;\mathrm{{km\,s^{{-1}}}}$')
    ax2.legend(frameon=False)

    kick_fig = output_dir / f"{self.prefix}_hodograph_r{self.radius}.png"
    fig.tight_layout()
    fig.savefig(output_dir / f'{self.prefix}_hodograph_r{self.radius}.png', dpi=150)
    plt.close(fig)
    print(f"  {_style('$', _DIM)} Wrote {_style(kick_fig, _CYAN)}...")


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  CLI for merger-time.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  None.
  """
  parser = argparse.ArgumentParser(
      description="Merger time [M_sun] from the peak of the GW (2,2) mode.")
  parser.add_argument("--simpath", required=True,
                      help="Simulation directory containing output-XXXX/waveforms.")
  parser.add_argument("--radius", type=float, default=300.0,
                      help="GW extraction radius (must match rpsi4_*_RRRR.txt). "
                           "Default: 300.")
  parser.add_argument("--batchtools", action=argparse.BooleanOptionalAction, default=True,
                      help="Read waveforms from <simpath>/output-XXXX/waveforms "
                           "(default); --no-batchtools reads <simpath>/waveforms.")
  parser.add_argument("--out", required=True,
                      help="Output file for the merger time (merger_time.txt).")
  args = parser.parse_args(argv)

  wave = Waveform(args.simpath, args.radius, batchtools=args.batchtools)
  if wave.psi4_data is None:
    raise SystemExit(f"ERROR: no rpsi4 data at r = {wave.radius_key} under {args.simpath}. "
                     f"Check the simpath and the waveform extraction radius.")
  wave.merger_time()
  wave.write_merger_time(args.out)


if __name__ == "__main__":
  main()
