"""
Global properties of the post-merger disk from an AthenaK BHNS 3D snapshot.

The analysis needs the fields in FIELDS (primitives, cell-centered field, ADM metric,
lapse and shift). They are found by name in any output block (see kplot.utils.catalog),
either in 3D bin dumps (--source bin, e.g. mhd_w_bcc, adm and z4c_gauge) or in an sph
volume around the black hole (--source sph, e.g. r_spacing = log, center_tracker = 0).
On an sph volume the grid spacing is taken from the AMR mesh rebuilt from the parfile next
to the dumps and the tracker positions (kplot.system.meshblocks.predict_cell_size). If the
refinement cannot be rebuilt (e.g. a data-dependent criterion) or no parfile or tracker is
found, the MRI quality factors and the dz diagnostics are NaN. The attribute 'grid' of a
snapshot says where its spacing comes from: 'native', 'rebuilt' or 'none'.

Using the .h5 version of the evolution table used for the simulations,
a bunch of diagnostics involving the post-merger disk are calculated and
stored per snapshot.

Outputs (written to --outdir):
  disk.h5: one group per snapshot, '<snapshot>', with
             attrs       time_code, time_ms, center, r_ah, r_exclude, m_total_above_floor,
                         m_inside_r_exclude, m_inside_remnant, grid, complete
             scalars/    the disk scalars below, rho_cut_sensitivity and enclosed_disk_mass
             histograms/ Ye, entropy_kB, T_MeV, dz_m (edges, mass) and jrho (the j-rho
                         histograms with their bin edges)
             profiles/   cylindrical: radial profiles of important quantities, i.e.
                         temperature etc., including Q_*, fB_*_M, betainv_M/p50, dz_p50_m,
                         H_over_dz, P_orb_ms
                         parker: spherical-radius profiles of the Parker (P) and undular
                         Newcomb (N_u) criteria over all polar angles
                         (see documentation/parker/parker.md)
           and the run settings and units as file attributes.
  disk_scalars.png, disk_parker_spacetime.png, disk_histograms.mp4, disk_jrho.mp4,
  disk_profiles.mp4 (plot step).

Reading the output:
  import h5py
  import numpy as np
  with h5py.File("disk.h5", "r") as f:
    snaps = sorted(f, key=lambda s: f[s].attrs["time_code"])
    t_ms  = np.array([f[s].attrs["time_ms"] for s in snaps])
    M     = np.array([f[s]["scalars/M_MSUN_CGS"][()] for s in snaps])
    g = f[snaps[-1]]
    Ye_pct = g["scalars/Ye_pct"][:]                       # 5/25/50/75/95 percentiles
    edges, mass = g["histograms/Ye/edges"][:], g["histograms/Ye/mass"][:]
    jrho = g["histograms/jrho"]                          # top_ext, ..., rho_edges, j_edges
    R, Sigma = g["profiles/cylindrical/R_mid"][:], g["profiles/cylindrical/Sigma_g_cm2"][:]
    r, f_P = g["profiles/parker/r_mid"][:], g["profiles/parker/P_f_unstable"][:]
  Or, all snapshots sorted by time as dicts: kplot.volume.disk._load(outdir).

The written scalars are:
  j_mean - mass-weighted mean specific angular momentum (J/M)
  Ye_mean - mass-weighted mean electron fraction
  s_mean - mass-weighted mean entropy
  T_mean_MeV - mass-weighted mean temperature (MeV)
  rho_mean_cgs - mass-weighted mean density (in cgs)
  rho_max_cgs - max density in the mask (in cgs)
  T_max_MeV - max temperature in the mask (MeV)
  Rcyl_mean - mass-weighted mean cylindrical radius
  rsph_mean - mass-weighted mean spherical radius
  z_rms - RMS height above/below equatorial plane (mass-weighted)
  z_half - mass-weighted median of |z| (half-mass height)
  Omega_mean - mass-weighted mean angular velocity
  bsq_mean - mass-weighted mean magnetic field squared (code units)
  beta_plasma_mean - mass-weighted mean plasma beta (2*press/b^2)
  sigma_mean - mass-weighted mean magnetization (b^2/rho)
  Q_z_mean, Q_z_pct, Q_z_f10 - precomputed quality-factor (mean, percentiles, fraction of mass above 10)
  Q_phi_mean, Q_phi_pct, Q_phi_f10 - same for the toroidal quality factor Q_phi
  Q_tot_mean, Q_tot_pct, Q_tot_f10 - same for Q_tot, built from the full comoving |b|
                                     (Siegel & Metzger 2017 convention)
  fB_R_M, fB_phi_M, fB_z_M - mass-weighted field composition <B_i B^i>_M / <B^2>_M
  betainv_mean, betainv_pct, betainv_ratio, betainv_max - inverse plasma beta b^2/(2p):
                             mass-weighted mean and percentiles, <b^2/2>_M / <p>_M, max
  dz_pct_m, dz_min_m, f_M_finest - mass-weighted dz percentiles in the disk (m), the finest
                                   dz on the mesh (m), disk mass fraction on that level
  E_R, E_tor, E_z, E_pol, E_B - Eulerian magnetic energy 0.5 B^2 sqrt(g) dV in B_R, B_phi, B_z,
                               B_R + B_z and in total (E_B = E_R + E_tor + E_z)
  BR2_Bphi2, Bpol2_Btor2, Bz2_BR2 - volume-averaged field energy ratios (HGK 2011: BR2_Bphi2 ~ 0.2
                                    for well-resolved MRI turbulence)
  alpha_mag - Maxwell stress over magnetic pressure, -2 <B_R B_phi> / <B^2> (HGK 2011: ~ 0.3-0.4)
  alpha_<ij>, alphaM_<ij> - <|(rho h uh_i uh_j - b_i b_j)/P|>_M and <|b_i b_j/P|>_M for ij = Rphi,
                            xy, xz, yz and rho >= 1e7 g/cm^3 (Hayashi et al. 2023, Eqs. 13-14)
  B_rms_G - RMS magnetic field strength (in Gauss)
  B_max_G - max magnetic field strength (in Gauss)
  B_max_tor_G, B_max_pol_G - max toroidal (B_phi) and poloidal (B_R, B_z) field strength (in Gauss)
  B_avg_disk_G, B_pol_avg_disk_G, B_tor_avg_disk_G - volume-averaged |B|, |B_pol|, |B_tor| (in Gauss)
                             over the disk with rho > 1e8 g/cm^3 (Izquierdo et al. 2025)
  B_avg_bulk_G, B_pol_avg_bulk_G, B_tor_avg_bulk_G - same over the bulk (densest 75% of that mass);
                             rho_bulk_g_cm3 is the bulk's density threshold
  E_mag - total magnetic energy (integral of 0.5*b^2*W*sqrt(g)*dV)
  Ye_pct, s_pct, T_pct, R_pct - weighted 5/25/50/75/95 percentiles of Ye, entropy, temperature, and cylindrical radius
"""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
import argparse
import os
import shutil
import tempfile
from pathlib import Path

# Third-party libraries.
import h5py
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# AthenaK utility.
from kplot.system.horizon import HorizonFinder
from kplot.system.meshblocks import predict_cell_size
from kplot.system.tracker import Tracker
from kplot.utils.bin3d import tracker_center
from kplot.utils.catalog import GAUGE, HYDRO, MAGNETIC, METRIC, dump_dirs, find, scan
from kplot.utils.constants import RHO_UNIT, B_UNIT, MEV, CLIGHT_CGS, MSUN_CGS, L_UNIT, \
                                  KM, JSPEC_UNIT, T_UNIT, P_UNIT, J_UNIT
from kplot.utils.eos import EOSTable
from kplot.utils.memory import peak_rss_gb, reset_peak_rss
from kplot.utils.movie import make_movies
from kplot.utils.parallel import default_workers, pool_imap
from kplot.utils.plotting import COLORS, STYLE, savefig, time_axis
from kplot.volume.cells import read_cells
from kplot.utils.style import _style, _DIM, _BOLD, _CYAN

FIELDS = HYDRO + MAGNETIC + METRIC + GAUGE


# =============================================================
# Multiprocess worker.
# =============================================================
# Per-worker state.
_W_EOS     = None
_W_TRACKER = None
_W_TRACKERS = None
_W_HORIZON = None


def _init_disk_worker(eos: EOSTable, trackers: dict | None, horizon: dict | None) -> None:
  """
  Pool initializer: store the EOS and the tracker/horizon data.

  Parameters:
  eos (EOSTable): EOS table.
  trackers (dict): {object: tracker data}, or None; object 0 sets the center.
  horizon (dict): Horizon data from HorizonFinder, or None.

  Returns:
  None.
  """
  global _W_EOS, _W_TRACKER, _W_TRACKERS, _W_HORIZON
  _W_EOS      = eos
  _W_TRACKERS = trackers or None
  _W_TRACKER  = (trackers or {}).get(0)
  _W_HORIZON  = horizon


def _process_snapshot_disk(args: tuple) -> dict:
  """
  Per-snapshot worker for the disk analysis.

  Parameters:
  args (tuple): The snapshot followed by the analysis settings, as built in analyze.

  Returns:
  All outputs of the snapshot, written to disk.h5 by analyze.
  """
  # Unpack.
  (snap, rho_cut, rho_keep, rho_remnant, bound_criterion, r_exclude, center,
  r_disk_max, nbins, rmax, parker_dir, parker_eps, parker_rmax, parker_smooth,
  print_memory) = args

  snapshot = snap.tag
  if print_memory: reset_peak_rss()


  # =============================================================
  # Cells.
  # =============================================================
  cells = read_cells(snap, None if rho_keep is None else rho_keep / RHO_UNIT)
  time, grid, origin = cells.time, cells.grid, cells.origin
  x, y, z, dV, dz, h_cell = cells.x, cells.y, cells.z, cells.dV, cells.dz, cells.h
  dz_min, ncells_total = cells.dz_min, cells.ncells_total
  grid_kind = "native" if np.isfinite(dz_min) else "none"
  if grid_kind == "none":
    rebuilt = predict_cell_size(cells.pars, _W_TRACKERS, time, x, y, z)
    if rebuilt is not None:
      dz, dz_min = rebuilt
      grid_kind = "rebuilt"
  d = cells.data
  del cells

  rho, press, ye, temp = d.pop("dens"), d.pop("press"), d.pop("s_00"), d.pop("temperature")
  velx, vely, velz = d.pop("velx"), d.pop("vely"), d.pop("velz")
  Bx, By, Bz = d.pop("bcc1"), d.pop("bcc2"), d.pop("bcc3")
  alpha = d.pop("z4c_alpha")
  betax, betay, betaz = d.pop("z4c_betax"), d.pop("z4c_betay"), d.pop("z4c_betaz")
  gxx, gxy, gxz = d.pop("adm_gxx"), d.pop("adm_gxy"), d.pop("adm_gxz")
  gyy, gyz, gzz = d.pop("adm_gyy"), d.pop("adm_gyz"), d.pop("adm_gzz")
  del d

  # Get the center of the remnant and the radius of the black hole.
  if _W_TRACKER is None and center is None and origin is not None:
    center = list(origin)
  center = tracker_center(_W_TRACKER, time, center)

  r_ah = np.nan
  if _W_HORIZON is not None:
    horizon     = _W_HORIZON
    horizon_idx = np.argmin(np.abs(horizon["time"] - time))
    r_ah  = horizon["meanradius"][horizon_idx]

  r_exclude = r_exclude if r_exclude is not None else (
              r_ah if np.isfinite(r_ah) else 0.0)


  # =============================================================
  # Metric.
  # =============================================================
  # Compute the volume factor.
  sqrtg = np.sqrt(gxx * gyy * gzz +
              2 * gxy * gxz * gyz -
                  gxx * gyz * gyz -
                  gyy * gxz * gxz -
                  gzz * gxy * gxy)


  # =============================================================
  # Kinematics.
  # =============================================================
  # W and ut_d for bound vs. unbound.
  W = np.sqrt(1.0 + (gxx * velx * velx + 2.0 * gxy * velx * vely +
                      2.0 * gxz * velx * velz + gyy * vely * vely +
                      2.0 * gyz * vely * velz + gzz * velz * velz).astype(np.float64))
  ut_d = -alpha * W \
        + gxx * betax * velx + gyy * betay * vely \
        + gzz * betaz * velz \
        + gxy * (betax * vely + betay * velx) \
        + gxz * (betax * velz + betaz * velx) \
        + gyz * (betay * velz + betaz * vely)

  # Spatial components of u_\mu.
  ux_d = gxx * velx + gxy * vely + gxz * velz
  uy_d = gxy * velx + gyy * vely + gyz * velz
  uz_d = gxz * velx + gyz * vely + gzz * velz

  # u^i.
  ut_u = W / alpha
  ux_u = velx - ut_u * betax
  uy_u = vely - ut_u * betay
  uz_u = velz - ut_u * betaz
  del ut_u # Free up memory.

  # Coordinate 3-velocity dx^i/dt = alpha utilde^i / W - beta^i
  vcx = (alpha * velx / W - betax).astype(np.float32)
  vcy = (alpha * vely / W - betay).astype(np.float32)


  # =============================================================
  # Magnetic field.
  # =============================================================
  # bcc is the densitized Eulerian field: B^i = bcc^i / sqrt(gamma).
  Bx /= sqrtg
  By /= sqrtg
  Bz /= sqrtg

  # Magnetic field amplitude in the Eulerian frame.
  Bsq = gxx * Bx * Bx + 2.0 * gxy * Bx * By + 2.0 * gxz * Bx * Bz + \
        gyy * By * By + 2.0 * gyz * By * Bz + gzz * Bz * Bz

  BWv = (gxx * Bx * velx + gyy * By * vely + gzz * Bz * velz + \
        gxy * (Bx * vely + velx * By) + \
        gxz * (Bx * velz + velx * Bz) + \
        gyz * (By * velz + vely * Bz)).astype(np.float32)
  del velx, vely, velz # Free up memory.

  # Magnetic field amplitude in the fluid frame.
  bsq = ((Bsq + BWv * BWv) / (W * W)).astype(np.float32)

  # Magnetic field in fluid frame with upper index.
  bt_u = BWv / alpha
  bx_u = (Bx + alpha * bt_u * ux_u) / W
  by_u = (By + alpha * bt_u * uy_u) / W
  bz_u = (Bz + alpha * bt_u * uz_u) / W
  del ux_u, uy_u, uz_u # Free up memory.

  # Magnetic field in fluid frame with lower index.
  bx_d = ((gxx * (bx_u + betax * bt_u) +
           gxy * (by_u + betay * bt_u) +
           gxz * (bz_u + betaz * bt_u))).astype(np.float32)
  by_d = ((gxy * (bx_u + betax * bt_u) +
           gyy * (by_u + betay * bt_u) +
           gyz * (bz_u + betaz * bt_u))).astype(np.float32)
  bz_d = ((gxz * (bx_u + betax * bt_u) +
           gyz * (by_u + betay * bt_u) +
           gzz * (bz_u + betaz * bt_u))).astype(np.float32)

  # Eulerian field with lower index, B_i = gamma_ij B^j (toroidal/poloidal split).
  Bx_d = (gxx * Bx + gxy * By + gxz * Bz).astype(np.float32)
  By_d = (gxy * Bx + gyy * By + gyz * Bz).astype(np.float32)
  Bz_d = (gxz * Bx + gyz * By + gzz * Bz).astype(np.float32)

  del alpha, betax, betay, betaz, gxx, gxy, gxz, \
      gyy, gyz, gzz, bt_u, bx_u, by_u, bz_u # Free up memory.


  # =============================================================
  # EOS.
  # =============================================================
  tab      = _W_EOS
  rho_cgs  = rho * RHO_UNIT
  mb_g     = tab.mb * MEV / CLIGHT_CGS**2
  nb       = rho_cgs * (1.0e-39 / mb_g)
  log_nb   = np.clip(np.log(nb), tab.nb_min, tab.nb_max)
  ye_clip  = np.clip(ye, tab.ye_min, tab.ye_max)
  bad_temp = ~(temp > 0.0)
  temp     = np.where(bad_temp, np.float32(np.exp(tab.t_min)), temp)
  log_temp = np.clip(np.log(temp), tab.t_min, tab.t_max)

  # Call the interpolator.
  eosvals = tab.interpolate(log_nb, ye_clip, log_temp)

  # Compute the enthalpy and store the entropy.
  h = 1.0 + eosvals["Q7"] + eosvals["Q1"] / tab.mb
  bad_press = ~(press > 0.0)
  press = np.where(bad_press, eosvals["Q1"] * nb * MEV_PER_FM3_TO_CGS / P_UNIT, press).astype(np.float32)
  n_fixed = {"n_fixed_temperature": int(bad_temp.sum()), "n_fixed_press": int(bad_press.sum())}
  del bad_temp, bad_press
  entropy = eosvals["Q2"].astype(np.float32)

  # Unbound material (geodesic: -u_t > 1; Bernoulli: -h u_t > h_min).
  unbound_geo  = ut_d < -1.0
  unbound_bern = h * ut_d < -tab.hmin
  unbound      = unbound_bern if bound_criterion == "bernoulli" else unbound_geo
  del ut_d, unbound_geo, unbound_bern # Free up memory.

  # Adiabatic index Gamma_1 = (dln p/dln rho)_s = c_s^2 (e + p) / p = c_s^2 h m_b / Q1.
  gamma1 = (eosvals["cs2"] * h * tab.mb / np.maximum(eosvals["Q1"], 1e-30)).astype(np.float32)

  del eosvals, nb, rho_cgs, log_nb, ye_clip, log_temp # Free up memory.


  # =============================================================
  # Geometry relative to BH/NS.
  # =============================================================
  xg = x - center[0]
  yg = y - center[1]
  zg = z - center[2]
  del x, y, z # Free up memory.
  Rcyl = np.hypot(xg, yg)
  rsph = np.sqrt(xg * xg + yg * yg + zg * zg)


  # =============================================================
  # Mass, angular momentum.
  # =============================================================
  # Compute the conserved rest mass.
  dM = rho * W * sqrtg * dV

  # Exact GR specific angular momentum: j = h u_phi, u_phi = -y u_x + x u_y.
  # dJ = dM j is only summed over masks, so integrate() forms it per mask.
  u_phi = -yg * ux_d + xg * uy_d
  j_spec = h * u_phi
  b_phi = -yg * bx_d + xg * by_d

  # Toroidal/poloidal split of the Eulerian field B^i around the BH. The mixed
  # products B_RR = B_R B^R, B_PP = B_phi B^phi, B_ZZ = B_z B^z sum exactly to
  # B^2 = B_i B^i, and B_RP = B^R B_phi is the Maxwell stress. (The comoving b^i
  # is boosted along the mostly toroidal orbital velocity, so b_i b^i > b^2.)
  # b_phih = b_phi / R is the comoving toroidal component used for Q_phi, in the
  # same (covariant) convention as bz_d in Q_z.
  with np.errstate(divide="ignore", invalid="ignore"):
    Rinv   = 1.0 / np.maximum(Rcyl, 1e-30)
    BR_u   = (xg * Bx + yg * By) * Rinv
    BP_d   = (-yg * Bx_d + xg * By_d) * Rinv
    B_RR   = ((xg * Bx_d + yg * By_d) * Rinv * BR_u).astype(np.float32)
    B_PP   = (BP_d * (-yg * Bx + xg * By) * Rinv).astype(np.float32)
    B_ZZ   = (Bz_d * Bz).astype(np.float32)
    B_RP   = (BR_u * BP_d).astype(np.float32)
    b_phih = (b_phi * Rinv).astype(np.float32)
  del Rinv, BR_u, BP_d, Bx_d, By_d, Bz_d, Bx, By, Bz # Free up memory.

  # Full MHD angular momentum: T^t_phi = (rho h + b^2) u^t u_phi - b^t b_phi,
  # with alpha u^t = W and alpha b^t = BWv.
  dJ_mhd = sqrtg * ((rho * h + bsq) * W * u_phi - BWv * b_phi) * dV
  del BWv # Free up memory.

  # Angular velocity Omega = dphi/dt.
  Rsafe = np.maximum(Rcyl, 1e-30)
  with np.errstate(divide="ignore", invalid="ignore"):
    omega = ((xg * vcy - yg * vcx) / Rsafe**2).astype(np.float32)
    v_rad = ((xg * vcx + yg * vcy) / Rsafe).astype(np.float32)
  del vcx, vcy, u_phi, Rsafe # Free up memory.


  # =============================================================
  # Masks.
  # =============================================================
  # Criteria:
  # - if BH is present, be outside
  # - has to be bound material, i.e. not fulfilling geodesic/Bernoulli crit.
  # - density has to be larger than some cut
  # - density has to be lower than some upper threshold (only for BNS remnant)
  # - radius has to smaller than some value (optional; to remove tidal tails)
  # - unbound: computed with the EOS above
  outside_bh = rsph > r_exclude

  rho_cut_code = rho_cut / RHO_UNIT
  rho_rem_code = rho_remnant / RHO_UNIT

  dense = rho > rho_cut_code
  not_remnant = rho < rho_rem_code
  disk = dense & not_remnant & outside_bh & ~unbound
  if r_disk_max is not None:
    disk &= Rcyl < r_disk_max


  # =============================================================
  # Anisotropic stress.
  # =============================================================
  # Hayashi et al. (2023, arXiv:2211.07158), Eqs. (13)-(14), with uh_i = u_i minus its
  # azimuthal mean in (R, z/R) bins instead of the local time average.
  with np.errstate(divide="ignore", invalid="ignore"):
    Rinv = 1.0 / np.maximum(Rcyl, 1e-30)
    uR_d = (xg * ux_d + yg * uy_d) * Rinv
    uP_d = (-yg * ux_d + xg * uy_d) * Rinv
    bR_d = (xg * bx_d + yg * by_d) * Rinv
    bP_d = (-yg * bx_d + xg * by_d) * Rinv

  a_edges = np.geomspace(max(r_exclude, 1.0), rmax, nbins + 1)
  a_iR    = np.clip(np.digitize(Rcyl, a_edges) - 1, 0, nbins - 1)
  a_iz    = np.clip(((np.clip(zg * Rinv, -1.0, 1.0) + 1.0) * 0.5 * ANISO_NZ).astype(np.int64),
                    0, ANISO_NZ - 1)
  a_bin   = a_iR * ANISO_NZ + a_iz
  a_w     = np.where(disk, dM, 0.0)
  def phi_mean(q: np.ndarray) -> np.ndarray:
    """
    Mass-weighted azimuthal mean of q in its (R, z/R) bin, on the kept cells.

    Parameters:
    q (np.ndarray): Field on the kept cells.

    Returns:
    The bin mean at each cell (0 for empty bins).
    """
    return np.nan_to_num(binned_wmean(a_bin, q, a_w, nbins * ANISO_NZ))[a_bin]

  duR = uR_d - phi_mean(uR_d)
  duP = uP_d - phi_mean(uP_d)
  duz = uz_d - phi_mean(uz_d)
  dux = (xg * duR - yg * duP) * Rinv
  duy = (yg * duR + xg * duP) * Rinv
  del a_edges, a_iR, a_iz, a_bin, a_w, uR_d, uP_d, ux_d, uy_d, uz_d, Rinv # Free up memory.

  rhoh  = rho * h
  Pinv  = 1.0 / np.maximum(press, 1e-30)
  comps = {"Rphi": (duR, duP, bR_d, bP_d), "xy": (dux, duy, bx_d, by_d),
           "xz": (dux, duz, bx_d, bz_d), "yz": (duy, duz, by_d, bz_d)}
  aniso = {}
  for c, (ui, uj, bi, bj) in comps.items():
    aniso[f"alpha_{c}"]  = np.abs((rhoh * ui * uj - bi * bj) * Pinv).astype(np.float32)
    aniso[f"alphaM_{c}"] = np.abs(bi * bj * Pinv).astype(np.float32)
  aniso_ok = rho >= ANISO_RHO_MIN / RHO_UNIT
  del comps, ui, uj, bi, bj, rhoh, Pinv, duR, duP, duz, dux, duy, \
      bR_d, bP_d, bx_d, by_d # Free up memory.


  # =============================================================
  # Parker instability.
  # =============================================================
  # Two local criteria, both unstable for < 0 (documentation/parker/parker.md),
  # with derivatives along n = sign(z) z_hat (parker_dir = z, away from the
  # midplane) or n = r_hat from the BH (parker_dir = r, as in Jiang et al. 2025):
  #   Parker (Eq. 16 of Jiang et al. 2025), b = 1/beta = b^2/(2p):
  #     P   = dln p/dln rho - 1 - b (1 + 2b) / (2 + 3b)
  #   Newcomb (1961) undular, with rho g = -dn (p + b^2/2) (magnetohydrostatics):
  #     A   = -dn ln rho,  G = -dn (p + b^2/2) / (Gamma_1 p),  N_u = (A - G) / (|A| + |G|)
  # ln rho, ln p and p + b^2/2 are box-smoothed over parker_smooth^3 cells (inside each
  # meshblock on the AMR grid) before differencing to suppress cell-scale turbulence.
  if parker_dir == "z":
    n_comp = (("z", np.sign(zg).astype(np.float32)),)
  else:
    rinv   = 1.0 / np.maximum(rsph, 1e-30)
    n_comp = (("x", xg * rinv), ("y", yg * rinv), ("z", zg * rinv))
    del rinv
  n_axes = "".join(a for a, _ in n_comp)


  def d_dn(q: np.ndarray) -> np.ndarray:
    """
    n . grad q on the grid (smoothed over parker_smooth cells).

    Parameters:
    q (np.ndarray): Field on the kept cells.

    Returns:
    The directional derivative on the kept cells.
    """
    g = grid.gradient(q, n_axes, parker_smooth)
    out = np.zeros(q.size, dtype=np.float32)
    for a, nc in n_comp:
      out += g[a] * nc
    return out

  with np.errstate(divide="ignore", invalid="ignore"):
    dlnrho = d_dn(np.log(rho))
    dlnp   = d_dn(np.log(press))
    dptot  = d_dn(press + 0.5 * bsq)
  del n_comp # Free up memory.
  betainv = (0.5 * bsq / np.maximum(press, 1e-30)).astype(np.float32)
  buoy_ok = dense & outside_bh

  with np.errstate(divide="ignore", invalid="ignore"):
    gbg    = (dlnp / dlnrho).astype(np.float32)
    parker = (gbg - 1.0 -
              betainv * (1.0 + 2.0 * betainv) / (2.0 + 3.0 * betainv)).astype(np.float32)
    # Drop cells where rho is flat along n (e.g. the midplane for n = z).
    parker_ok = buoy_ok & np.isfinite(parker) & (np.abs(dlnrho) * h_cell > parker_eps)

    A_strat  = -dlnrho
    G_buoy   = -dptot / (gamma1 * press)
    A_plus_G = np.abs(A_strat) + np.abs(G_buoy)
    newcomb  = ((A_strat - G_buoy) / A_plus_G).astype(np.float32)
    newcomb_ok = buoy_ok & np.isfinite(newcomb) & (A_plus_G * h_cell > parker_eps)
  parker[~parker_ok]   = np.nan
  newcomb[~newcomb_ok] = np.nan
  del dlnp, dlnrho, dptot, A_strat, G_buoy, A_plus_G # Free up memory.

  # Spacetime-diagram profile: proper-volume-weighted statistics in spherical
  # radius bins around the BH over all polar angles.
  p_edges = np.geomspace(max(r_exclude, 1.0), parker_rmax, nbins + 1)
  p_idx   = np.digitize(rsph, p_edges) - 1
  p_in    = buoy_ok & (p_idx >= 0) & (p_idx < nbins)
  dVp     = sqrtg * dV
  i_in    = p_idx[p_in]
  V_in    = np.bincount(i_in, weights=dVp[p_in], minlength=nbins)
  parker_prof = {
    "r_lo"          : p_edges[:-1],
    "r_hi"          : p_edges[1:],
    "r_mid"         : np.sqrt(p_edges[:-1] * p_edges[1:]),
    "n_cells"       : np.bincount(i_in, minlength=nbins),
    "betainv_mean"  : binned_wmean(i_in, betainv[p_in], dVp[p_in], nbins),
    "gamma1_mean"   : binned_wmean(i_in, gamma1[p_in], dVp[p_in], nbins),
    "rho_mean_g_cm3": binned_wmean(i_in, rho[p_in], dVp[p_in], nbins) * RHO_UNIT,
  }
  for name, crit, ok in (("P", parker, parker_ok), ("N", newcomb, newcomb_ok)):
    m     = p_in & ok
    i_m   = p_idx[m]
    V_m   = np.bincount(i_m, weights=dVp[m], minlength=nbins)
    V_neg = np.bincount(i_m, weights=dVp[m] * (crit[m] < 0.0), minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
      parker_prof[f"{name}_f_valid"]    = np.where(V_in > 0, V_m / V_in, np.nan)
      parker_prof[f"{name}_f_unstable"] = np.where(V_m > 0, V_neg / V_m, np.nan)
    parker_prof[f"{name}_mean"] = binned_wmean(i_m, crit[m], dVp[m], nbins)
    parker_prof[f"{name}_p50"]  = binned_wquantile(i_m, crit[m], dVp[m], nbins, 0.5)

  crit = ok = None
  del p_idx, p_in, dVp, i_in, m, i_m, buoy_ok, gamma1, gbg # Free up memory.


  # =============================================================
  # MRI analysis.
  # =============================================================
  # Quality factors Q_i = lambda_MRI,i / dx_i with lambda_MRI,i = 2 pi |v_A,i| / Omega
  # (Hawley, Guan & Krolik 2011, Secs. 3.1-3.2). On the Cartesian grid the cell width
  # along phi is taken as dz (cubic cells). Q_tot uses the full comoving field
  # |b| = sqrt(b^mu b_mu) instead of one component, as in Siegel & Metzger (2017,
  # arXiv:1705.05473), so Q_tot / Q_z = |b| / |b_z|.
  with np.errstate(divide="ignore", invalid="ignore"):
    lambda_z   = np.abs(2.0 * np.pi * bz_d / (omega * np.sqrt(rho * h + bsq)))
    lambda_phi = np.abs(2.0 * np.pi * b_phih / (omega * np.sqrt(rho * h + bsq)))
    lambda_tot = np.abs(2.0 * np.pi * np.sqrt(bsq) / (omega * np.sqrt(rho * h + bsq)))
  Q_z   = (lambda_z / dz).astype(np.float32)
  Q_phi = (lambda_phi / dz).astype(np.float32)
  Q_tot = (lambda_tot / dz).astype(np.float32)
  del lambda_z, lambda_phi, lambda_tot, h, bz_d, b_phih # Free up memory.
  Q_ok = disk & np.isfinite(Q_z) & np.isfinite(Q_phi) & np.isfinite(Q_tot)

  dO = grid.gradient(omega, "xy")
  dOdx, dOdy = dO["x"], dO["y"]
  del dO
  with np.errstate(invalid="ignore"):
    dOmega_dR = ((xg * dOdx + yg * dOdy) / np.maximum(Rcyl, 1e-30)).astype(np.float32)
    mri = Q_ok & (dOmega_dR < 0.0)
  del dOdx, dOdy, dOmega_dR, xg, yg
  del parker, parker_ok, newcomb, newcomb_ok # Free up memory.

  wq     = dM[mri]
  Q_scal = {}
  for name, qv in (("Q_z", Q_z), ("Q_phi", Q_phi), ("Q_tot", Q_tot)):
    Q_scal[f"{name}_mean"] = wmean(qv[mri], wq)
    Q_scal[f"{name}_pct"]  = wpercentile(qv[mri], wq, [5, 25, 50, 75, 95]).tolist()
    Q_scal[f"{name}_f10"]  = (float(wq[qv[mri] > 10.0].sum() / wq.sum())
                              if wq.sum() > 0.0 else np.nan)

  qv = None # Loop variable, still references Q_tot[mri].
  del b_phi, wq # Free up memory.


  # =============================================================
  # Integrals.
  # =============================================================
  def integrate(mask: np.ndarray) -> dict:
    """
    Volume-integrated quantities of the cells in mask.

    Parameters:
    mask (np.ndarray): Boolean selection of the kept cells.

    Returns:
    The integrated scalars, keyed by name.
    """
    w   = dM[mask]
    M   = float(w.sum())
    out = {
      "n_cells": int(mask.sum()),
      "M_MSUN_CGS": M,
      "M_g": M * MSUN_CGS,
      "J": float((w * j_spec[mask]).sum()),
      "J_mhd": float(dJ_mhd[mask].sum()),
    }
    if M > 0:
      out.update({
        "j_mean"          : out["J"] / M,
        "Ye_mean"         : wmean(ye[mask], w),
        "s_mean"          : wmean(entropy[mask], w),
        "T_mean_MeV"      : wmean(temp[mask], w),
        "rho_mean_cgs"    : wmean(rho[mask], w) * RHO_UNIT,
        "rho_max_cgs"     : float(rho[mask].max()) * RHO_UNIT,
        "T_max_MeV"       : float(temp[mask].max()),
        "Rcyl_mean"       : wmean(Rcyl[mask], w),
        "rsph_mean"       : wmean(rsph[mask], w),
        "z_rms"           : float(np.sqrt(wmean(zg[mask]**2, w))),
        "z_half"          : float(wpercentile(np.abs(zg[mask]), w, [50])[0]),
        "Omega_mean"      : wmean(omega[mask], w),
        "bsq_mean"        : wmean(bsq[mask], w),
        "beta_plasma_mean": wmean(2.0 * press[mask] / np.maximum(bsq[mask], 1e-30), w),
        "sigma_mean"      : wmean(bsq[mask] / rho[mask], w),
        **Q_scal,
        "B_rms_G"         : float(np.sqrt(wmean(Bsq[mask], w))) * B_UNIT,
        "B_max_G"         : float(np.sqrt(Bsq[mask].max())) * B_UNIT,
        "B_max_tor_G"     : float(np.sqrt(max(B_PP[mask].max(), 0.0))) * B_UNIT,
        "B_max_pol_G"     : float(np.sqrt(max((B_RR[mask] + B_ZZ[mask]).max(), 0.0))) * B_UNIT,
        "E_mag"           : float((0.5 * bsq[mask] * W[mask] * sqrtg[mask] * dV[mask]).sum()),
        "Ye_pct"          : wpercentile(ye[mask], w, [5, 25, 50, 75, 95]).tolist(),
        "s_pct"           : wpercentile(entropy[mask], w, [5, 25, 50, 75, 95]).tolist(),
        "T_pct"           : wpercentile(temp[mask], w, [5, 25, 50, 75, 95]).tolist(),
        "R_pct"           : wpercentile(Rcyl[mask], w, [5, 25, 50, 75, 95]).tolist(),
      })
      out["v_mean"] = float(np.sqrt(np.maximum(1.0 - 1.0 / wmean(W[mask], w)**2, 0.0)))

      # Eulerian field geometry with the weight 0.5 sqrt(g) dV, i.e. volume-averaged
      # energy ratios and alpha_mag = -2 <B_R B_phi> / <B^2> (HGK 2011, Secs. 3.3-3.4).
      # sign(Omega) makes alpha_mag > 0 for MRI stresses in either rotation sense.
      wB     = 0.5 * sqrtg[mask] * dV[mask]
      E_R    = float((wB * B_RR[mask]).sum())
      E_phi  = float((wB * B_PP[mask]).sum())
      E_z    = float((wB * B_ZZ[mask]).sum())
      stress = float((wB * B_RP[mask]).sum())
      sgn    = np.sign(out["Omega_mean"]) if out["Omega_mean"] != 0.0 else 1.0
      ratio  = lambda a, b: a / b if b > 0.0 else float("nan")
      out.update({
        "E_R"        : E_R,
        "E_tor"      : E_phi,
        "E_z"        : E_z,
        "E_pol"      : E_R + E_z,
        "E_B"        : E_R + E_phi + E_z,
        "BR2_Bphi2"  : ratio(E_R, E_phi),
        "Bpol2_Btor2": ratio(E_R + E_z, E_phi),
        "Bz2_BR2"    : ratio(E_z, E_R),
        "alpha_mag"  : -2.0 * sgn * ratio(stress, E_R + E_phi + E_z),
      })

      # Mass-weighted field composition <B_i B^i>_M / <B^2>_M (sums to 1): the share
      # of the field seen by the bulk of the disk, which sets Q_z / Q_tot.
      wBm = w * (B_RR[mask] + B_PP[mask] + B_ZZ[mask])
      Bm  = float(wBm.sum())
      out.update({f"fB_{c}_M": ratio(float((w * Bc[mask]).sum()), Bm)
                  for c, Bc in (("R", B_RR), ("phi", B_PP), ("z", B_ZZ))})

      # Inverse plasma beta p_B / p = b^2 / (2p) (Siegel & Metzger 2017 convention):
      # mass-weighted mean, percentiles and ratio of mass-weighted averages.
      out.update({
        "betainv_mean" : wmean(betainv[mask], w),
        "betainv_pct"  : wpercentile(betainv[mask], w, [5, 25, 50, 75, 95]).tolist(),
        "betainv_ratio": ratio(float((w * 0.5 * bsq[mask]).sum()),
                               float((w * press[mask]).sum())),
        "betainv_max"  : float(betainv[mask].max()),
      })

      # Grid spacing in the disk: mass-weighted dz percentiles (m) and the mass
      # fraction on the finest level of the mesh.
      native = np.isfinite(dz_min)
      dz_m = dz[mask] * L_UNIT * 1.0e-2
      out.update({
        "dz_pct_m"    : (wpercentile(dz_m, w, [5, 25, 50, 75, 95]).tolist() if native
                         else [np.nan] * 5),
        "dz_min_m"    : dz_min * L_UNIT * 1.0e-2,
        "f_M_finest"  : float(w[dz[mask] <= 1.01 * dz_min].sum()) / M if native else np.nan,
      })

      a_mk = mask & aniso_ok
      out.update({k: wmean(v[a_mk], dM[a_mk]) for k, v in aniso.items()})
    return out

  res_disk        = integrate(disk)
  del rsph, dJ_mhd, W # Free up memory.

  # Volume-averaged field strengths <|B|>, <|B_pol|>, <|B_tor|> as in Izquierdo et al.
  # (2025, arXiv:2501.13154, Sec. II D, Fig. 5): over the disk with rho > BAVG_RHO_DISK
  # and over its bulk, the densest cells holding BAVG_BULK_FRAC of that mass.
  avg_disk = disk & (rho > BAVG_RHO_DISK / RHO_UNIT)
  order    = np.argsort(rho[avg_disk])[::-1] # densest first
  rho_a    = rho[avg_disk][order]
  cum_a    = np.cumsum(dM[avg_disk][order], dtype=np.float64)
  rho_bulk = (rho_a[np.searchsorted(cum_a, BAVG_BULK_FRAC * cum_a[-1])]
              if cum_a.size else np.inf)
  avg_bulk = avg_disk & (rho >= rho_bulk)
  B_mag    = {"B": np.sqrt(np.maximum(Bsq, 0.0)),
              "B_pol": np.sqrt(np.maximum(B_RR + B_ZZ, 0.0)),
              "B_tor": np.sqrt(np.maximum(B_PP, 0.0))}
  for region, mk in (("disk", avg_disk), ("bulk", avg_bulk)):
    wv = sqrtg[mk] * dV[mk]
    for name, Bv in B_mag.items():
      res_disk[f"{name}_avg_{region}_G"] = wmean(Bv[mk], wv) * B_UNIT
  res_disk["rho_bulk_g_cm3"] = float(rho_bulk) * RHO_UNIT
  del avg_disk, avg_bulk, order, rho_a, cum_a, B_mag, Bv, wv # Free up memory.

  Rcyl_km  = Rcyl * L_UNIT / KM
  disk_ext = disk & (Rcyl_km >= JRHO_R_INT_KM)
  disk_int = disk & (Rcyl_km <  JRHO_R_INT_KM)
  del Rcyl_km # Free up memory.

  rho_cgs    = rho * RHO_UNIT
  jspec_cgs  = j_spec * JSPEC_UNIT
  jdens_cgs  = rho_cgs * jspec_cgs
  jspec_1e16 = jspec_cgs * 1.0e-16

  M_disk = res_disk["M_MSUN_CGS"]


  def jrho_hist(mask: np.ndarray, yvals: np.ndarray, ybins: np.ndarray) -> np.ndarray:
    """
    Mass-weighted 2D histogram of density against yvals.

    Parameters:
    mask (np.ndarray): Boolean selection of the kept cells.
    yvals (np.ndarray): Values on the y-axis.
    ybins (np.ndarray): Bin edges of yvals.

    Returns:
    The histogram (normalized by the disk mass).
    """
    w = dM[mask] / M_disk if M_disk > 0 else dM[mask]
    return np.histogram2d(rho_cgs[mask], yvals[mask], bins=(JRHO_XBINS, ybins), weights=w)[0]

  jrho_hists = {
    "top_ext": jrho_hist(disk_ext, jdens_cgs, JRHO_YBINS_TOP),
    "top_int": jrho_hist(disk_int, jdens_cgs, JRHO_YBINS_TOP),
    "bot_ext": jrho_hist(disk_ext, jspec_1e16, JRHO_YBINS_BOT),
    "bot_int": jrho_hist(disk_int, jspec_1e16, JRHO_YBINS_BOT),
  }
  del rho_cgs, jspec_cgs, jdens_cgs, jspec_1e16, disk_ext, disk_int # Free up memory.

  # res_ejecta_bern = integrate(dense & outside_bh & unbound_bern)
  # res_ejecta_geo  = integrate(dense & outside_bh & unbound_geo)
  # res_all_out     = integrate(dense & outside_bh)

  # Sensitivity of the disk mass to the density floor.
  sens = []
  for cut_cgs in (1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12):
    base = (rho > cut_cgs / RHO_UNIT) & outside_bh
    mk = base & not_remnant & ~unbound
    if r_disk_max is not None:
      mk &= Rcyl < r_disk_max
    sens.append((cut_cgs, float(dM[mk].sum()), int(mk.sum()),
                  float(dM[base & unbound].sum())))

  # Enclosed disk mass as a function of cylindrical radius.
  encl = []
  for rr in (10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0, 1000.0):
    mk = disk & (Rcyl < rr)
    encl.append((rr, float(dM[mk].sum())))

  # Mass bookkeeping.
  m_total_kept = float(dM.sum())
  m_inside_bh  = float(dM[~outside_bh].sum())
  m_remnant    = float(dM[dense & outside_bh & ~not_remnant].sum())


  # =============================================================
  # Radial profiles.
  # =============================================================
  rmin_prof = max(r_exclude, 1.0)
  edges     = np.geomspace(rmin_prof, rmax, nbins + 1)
  idx       = np.digitize(Rcyl[disk], edges) - 1
  valid     = (idx >= 0) & (idx < nbins)
  idx       = idx[valid]

  wd    = dM[disk][valid]
  prof  = {"R_lo": edges[:-1], "R_hi": edges[1:],
            "R_mid": np.sqrt(edges[:-1] * edges[1:])}
  counts = np.bincount(idx, minlength=nbins)
  mass   = np.bincount(idx, weights=wd, minlength=nbins)


  def wprof(q: np.ndarray) -> np.ndarray:
    """
    Mass-weighted radial profile of q in the disk.

    Parameters:
    q (np.ndarray): Field on the kept cells.

    Returns:
    The profile (NaN for empty bins).
    """
    s = np.bincount(idx, weights=wd * q[disk][valid], minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
      return np.where(mass > 0, s / mass, np.nan)


  zmean = wprof(zg)
  zsq   = wprof(zg**2)
  with np.errstate(invalid="ignore"):
    H = np.sqrt(np.maximum(zsq - zmean**2, 0.0))

  dz_mid = np.abs(zg[disk][valid] - np.nan_to_num(zmean)[idx])
  z_half, z_90 = binned_wquantile(idx, dz_mid, wd, nbins, (0.5, 0.9))
  del dz_mid, zg # Free up memory.
  area = np.pi * (edges[1:]**2 - edges[:-1]**2)

  q_idx   = np.digitize(Rcyl[mri], edges) - 1
  del Rcyl # Free up memory.
  q_valid = (q_idx >= 0) & (q_idx < nbins)
  q_idx   = q_idx[q_valid]
  q_w     = dM[mri][q_valid]
  q_mass  = np.bincount(q_idx, weights=q_w, minlength=nbins)
  Q_prof  = {}
  for name, qv in (("Q_z", Q_z), ("Q_phi", Q_phi), ("Q_tot", Q_tot)):
    q_vals = qv[mri][q_valid]
    Q_prof[f"{name}_mean"] = binned_wmean(q_idx, q_vals, q_w, nbins)
    Q_prof[f"{name}_p50"], Q_prof[f"{name}_p90"] = \
      binned_wquantile(q_idx, q_vals, q_w, nbins, (0.5, 0.9))
  qv = None # Loop variable, still references Q_tot.
  del q_idx, q_valid, q_vals, q_w, mri, Q_z, Q_phi, Q_tot

  # Field geometry per R bin (same weights as in integrate()).
  wB_d = (0.5 * sqrtg * dV)[disk][valid]
  del sqrtg, dV # Free up memory.


  def bsum(q: np.ndarray) -> np.ndarray:
    """
    Binned radial sum of q weighted with the disk cell volume.

    Parameters:
    q (np.ndarray): Field on the kept cells.

    Returns:
    The sum per radial bin.
    """
    return np.bincount(idx, weights=wB_d * q[disk][valid], minlength=nbins)

  
  E_R_p, E_phi_p, E_z_p = bsum(B_RR), bsum(B_PP), bsum(B_ZZ)
  S_p                   = bsum(B_RP)
  del B_RP # Free up memory.
  E_b_p                 = E_R_p + E_phi_p + E_z_p
  sgn_p = np.where(np.nan_to_num(wprof(omega)) < 0.0, -1.0, 1.0)
  with np.errstate(invalid="ignore", divide="ignore"):
    B_prof = {
      "BR2_Bphi2"  : np.where(E_phi_p > 0, E_R_p / E_phi_p, np.nan),
      "Bpol2_Btor2": np.where(E_phi_p > 0, (E_R_p + E_z_p) / E_phi_p, np.nan),
      "Bz2_BR2"    : np.where(E_R_p > 0, E_z_p / E_R_p, np.nan),
      "alpha_mag"  : np.where(E_b_p > 0, -2.0 * sgn_p * S_p / E_b_p, np.nan),
    }
  del wB_d, E_R_p, E_phi_p, E_z_p, E_b_p, S_p, sgn_p # Free up memory.

  # Mass-weighted field composition, inverse plasma beta and grid spacing per R bin.
  wBm_p = wprof(B_RR + B_PP + B_ZZ)
  with np.errstate(invalid="ignore", divide="ignore"):
    for c, Bc in (("R", B_RR), ("phi", B_PP), ("z", B_ZZ)):
      B_prof[f"fB_{c}_M"] = np.where(wBm_p > 0, wprof(Bc) / wBm_p, np.nan)
    B_prof["betainv_M"]   = wprof(betainv)
    B_prof["betainv_p50"] = binned_wquantile(idx, betainv[disk][valid], wd, nbins, 0.5)
    dz_p50 = binned_wquantile(idx, dz[disk][valid], wd, nbins, 0.5)
    B_prof["dz_p50_m"]  = dz_p50 * L_UNIT * 1.0e-2
    B_prof["H_over_dz"] = H / dz_p50
    B_prof["P_orb_ms"]  = 2.0 * np.pi / np.abs(wprof(omega)) * T_UNIT * 1.0e3
  del wBm_p, dz_p50 # Free up memory.

  a_sel  = aniso_ok[disk][valid]
  A_prof = {k: binned_wmean(idx[a_sel], v[disk][valid][a_sel], wd[a_sel], nbins)
            for k, v in aniso.items()}
  del a_sel, aniso, aniso_ok # Free up memory.

  prof.update({
    "n_cells": counts,
    "M_shell_MSUN_CGS": mass,
    "M_cum_MSUN_CGS"  : np.cumsum(mass),
    "Sigma_code"      : np.where(area > 0, mass / area, np.nan),
    "Sigma_g_cm2"     : np.where(area > 0, mass / area, np.nan) * MSUN_CGS / L_UNIT**2,
    "rho_mean_g_cm3"  : wprof(rho) * RHO_UNIT,
    "Ye_mean"         : wprof(ye),
    "s_mean_kB"       : wprof(entropy),
    "T_mean_MeV"      : wprof(temp),
    "Omega_code"      : wprof(omega),
    "Omega_rad_s"     : wprof(omega) / T_UNIT,
    "j_spec"          : wprof(j_spec),
    "z_mean"          : zmean,
    "H"               : H,
    "H_over_R"        : H / prof["R_mid"],
    "z_half"          : z_half,
    "z_half_over_R"   : z_half / prof["R_mid"],
    "z_90"            : z_90,
    "beta_plasma"     : wprof(2.0 * press / np.maximum(bsq, 1e-30)),
    "B_rms_G"         : np.sqrt(np.maximum(wprof(Bsq), 0.0)) * B_UNIT,
    "v_R_code"        : wprof(v_rad),
    **Q_prof,
    "M_mri_MSUN_CGS"  : q_mass,
    **B_prof,
    **A_prof,
  })


  # =============================================================
  # Histograms.
  # =============================================================
  wd_all = dM[disk]
  hists = {}
  hist_specs = [("Ye", ye[disk], np.linspace(0.0, 0.6, 61)),
                ("entropy_kB", entropy[disk], np.linspace(0.0, 40.0, 81)),
                ("T_MeV", temp[disk], np.geomspace(0.4, 20.0, 61))]
  if np.isfinite(dz_min):
    hist_specs.append(("dz_m", dz[disk] * L_UNIT * 1.0e-2,
                       dz_min * L_UNIT * 1.0e-2 * 2.0**np.arange(-0.5, 12.0)))
  for name, q, bins in hist_specs:
    hh, ee = np.histogram(q, bins=bins, weights=wd_all)
    hists[name] = (ee, hh)


  # =============================================================
  # Outputs.
  # =============================================================
  if print_memory:
    print(f"{_style('$', _DIM)} [pid {os.getpid()}] {_style(snapshot, _BOLD)}: {len(rho)}/{ncells_total} cells kept, "
          f"peak RSS {peak_rss_gb():.2f} GB", flush=True)

  return {
    "snapshot": snapshot,
    "attrs": {"time_code": time, "time_ms": time * T_UNIT * 1e3,
              "center": np.asarray(center, dtype=float), "r_ah": r_ah,
              "r_exclude": r_exclude, "m_total_above_floor": m_total_kept,
              "m_inside_r_exclude": m_inside_bh, "m_inside_remnant": m_remnant,
              "grid": grid_kind, **n_fixed},
    "scalars": res_disk,
    "rho_cut_sensitivity": np.asarray(sens, dtype=float),
    "enclosed_disk_mass": np.asarray(encl, dtype=float),
    "histograms": hists,
    "jrho": jrho_hists,
    "cylindrical": prof,
    "parker": parker_prof,
  }


# =============================================================
# Constants and conversions.
# =============================================================
JRHO_XBINS     = np.geomspace(1.0e7, 1.0e13, 60)
JRHO_YBINS_TOP = np.geomspace(1.0e20, 1.0e31, 60)
JRHO_YBINS_BOT = np.linspace(0.0, 20.0, 60)
JRHO_R_INT_KM  = 10.0
JRHO_THRESHOLD = 1.0e-5

BAVG_RHO_DISK  = 1.0e8  # g/cm^3, disk density cut of Izquierdo et al. (2025)
BAVG_BULK_FRAC = 0.75   # bulk = densest cells holding this fraction of the disk mass

ANISO_RHO_MIN = 1.0e7 # g/cm^3, density cut of alpha_ij (Hayashi et al. 2023)
ANISO_NZ      = 40    # z/R bins in [-1, 1] of the azimuthal mean velocity

MEV_PER_FM3_TO_CGS = MEV * 1.0e39 # erg/cm^3 per MeV/fm^3

OUTPUT_FILE = "disk.h5"


# =============================================================
# Weighted statistics helpers.
# =============================================================
def wmean(x: np.ndarray, w: np.ndarray) -> float:
  """
  Weighted mean of x.

  Parameters:
  x (np.ndarray): Values.
  w (np.ndarray): Weights.

  Returns:
  The weighted mean (NaN if the weights sum to 0).
  """
  tot = w.sum()
  return float((x * w).sum() / tot) if tot > 0 else float("nan")


def binned_wmean(idx: np.ndarray, x: np.ndarray, w: np.ndarray, nbins: int) -> np.ndarray:
  """
  Weighted mean of x within each bin.

  Parameters:
  idx (np.ndarray): Bin index of each value.
  x (np.ndarray): Values.
  w (np.ndarray): Weights.
  nbins (int): Number of bins.

  Returns:
  The mean per bin (NaN for empty bins).
  """
  wsum = np.bincount(idx, weights=w, minlength=nbins)
  with np.errstate(invalid="ignore", divide="ignore"):
    return np.where(wsum > 0, np.bincount(idx, weights=w * x, minlength=nbins) / wsum, np.nan)


def binned_wquantile(idx: np.ndarray, x: np.ndarray, w: np.ndarray, nbins: int,
                     q: float | list[float]) -> np.ndarray:
  """
  Weighted quantile of x within each bin, in one pass.

  Used for the half-mass scale height: rms(z) is badly inflated by the
  low-density polar material that shares a cylindrical radius with the disk,
  so the |z| containing half the shell mass is the more robust thickness.

  Parameters:
  idx (np.ndarray): Bin index of each value.
  x (np.ndarray): Values.
  w (np.ndarray): Weights.
  nbins (int): Number of bins.
  q (float or list[float]): Quantile(s) in [0, 1]; a list shares one sort.

  Returns:
  The quantile per bin, shape (nbins,) or (len(q), nbins).
  """
  bidx  = idx.astype(np.int16) if nbins <= np.iinfo(np.int16).max else idx
  order = np.argsort(x)
  order = order[np.argsort(bidx[order], kind="stable")]
  xs, ws, bs = x[order], w[order], bidx[order]
  del order # Free up memory.
  # Accumulate in double: a float32 running sum over ~10^8 cells stops
  # resolving individual cell weights.
  cum = np.cumsum(ws, dtype=np.float64)
  start = np.searchsorted(bs, np.arange(nbins), side="left")
  stop = np.searchsorted(bs, np.arange(nbins), side="right")
  qs  = np.atleast_1d(np.asarray(q, dtype=float))
  out = np.full((qs.size, nbins), np.nan)
  for b in range(nbins):
    lo, hi = start[b], stop[b]
    if hi <= lo:
      continue
    base = cum[lo - 1] if lo > 0 else 0.0
    target = base + qs * (cum[hi - 1] - base)
    out[:, b] = xs[np.minimum(np.searchsorted(cum[lo:hi], target) + lo, hi - 1)]
  return out if np.ndim(q) else out[0]


def wpercentile(x: np.ndarray, w: np.ndarray, q: float | list[float]) -> np.ndarray:
  """
  Weighted percentiles.

  Parameters:
  x (np.ndarray): Values.
  w (np.ndarray): Weights.
  q (float or list[float]): Percentile(s) in percent.

  Returns:
  The percentile(s) (NaN if there are no weights).
  """
  if x.size == 0 or w.sum() <= 0:
    return np.full(np.shape(q), np.nan)
  order = np.argsort(x)
  xs, ws = x[order], w[order]
  # Accumulate in double (see binned_wquantile).
  cdf = np.cumsum(ws, dtype=np.float64) - 0.5 * ws
  cdf /= ws.sum(dtype=np.float64)
  return np.interp(np.asarray(q, dtype=float) / 100.0, cdf, xs)


# =============================================================
# Analyze.
# =============================================================
def _write_snapshot(path: Path, res: dict) -> None:
  """
  Write the outputs of one snapshot into its group of disk.h5.

  Parameters:
  path (Path): Path to disk.h5.
  res (dict): Outputs of _process_snapshot_disk.

  Returns:
  None.
  """
  with h5py.File(path, "a") as f:
    if res["snapshot"] in f:
      del f[res["snapshot"]]
    g = f.create_group(res["snapshot"])
    for k, v in res["attrs"].items():
      g.attrs[k] = v

    s = g.create_group("scalars")
    for k, v in res["scalars"].items():
      s[k] = np.asarray(v, dtype=float)
    s["rho_cut_sensitivity"] = res["rho_cut_sensitivity"]
    s["rho_cut_sensitivity"].attrs["columns"] = "rho_cut_g_cm3 M_disk_MSUN_CGS cells M_ejecta_MSUN_CGS"
    s["enclosed_disk_mass"] = res["enclosed_disk_mass"]
    s["enclosed_disk_mass"].attrs["columns"] = "R M_MSUN_CGS"

    h = g.create_group("histograms")
    for k, (edges, mass) in res["histograms"].items():
      h[f"{k}/edges"] = edges
      h[f"{k}/mass"]  = mass
    j = h.create_group("jrho")
    for k, v in res["jrho"].items():
      j[k] = v
    j["rho_edges"], j["j_edges"], j["jspec_edges"] = JRHO_XBINS, JRHO_YBINS_TOP, JRHO_YBINS_BOT

    for name in ("cylindrical", "parker"):
      p = g.create_group(f"profiles/{name}")
      for k, v in res[name].items():
        p[k] = np.asarray(v, dtype=float)
    g.attrs["complete"] = True


def analyze(simpath: str, outdir: str, eos_table: str, batchtools: bool = True,
            source: str = "bin", jobname: str | None = None,
            drop_first_bins: int | None = None, tracker: "str | Path | Tracker | None" = None,
            horizon: "str | Path | HorizonFinder | None" = None, rho_cut: float = 1.0e6, rho_keep: float | None = None,
            rho_remnant: float = 1.0e13, bound_criterion: str = "bernoulli",
            r_exclude: float | None = None, center: list | None = None,
            r_disk_max: float | None = None, nbins: int = 64, rmax: float = 1000.0,
            parker_dir: str = "z", parker_eps: float = 1.0e-3, parker_rmax: float | None = None,
            parker_smooth: int = 3, n_workers: int | None = None, overwrite: bool = False,
            print_memory: bool = False) -> None:
  """
  Run the disk analysis over every snapshot under simpath and write it to <outdir>/disk.h5.

  Parameters:
  simpath (str): simulation directory holding the output-XXXX segments, or (without
                 batchtools) the directory of the dumps.
  outdir (str): output directory.
  eos_table (str): path to the .h5 CompOSE table used for the evolution.
  batchtools (bool): whether simpath holds batchtools output-XXXX segments.
  source (str): 'bin' (3D bin dumps) or 'sph' (sph volume); the dumps are found by the
                fields in FIELDS, whatever their output block names.
  jobname (str): only use dumps named <jobname>.* (default: all).
  drop_first_bins (int): drop snapshots whose counter is below this (inspiral).
  tracker (str | Tracker): path to the merged tracker file, or a loaded Tracker
                           (its object 0 is used).
  horizon (str | HorizonFinder): path to the merged horizon summary file, or a
                                 loaded HorizonFinder.
  rho_cut (float): lower density threshold of the disk [g/cm^3].
  rho_keep (float): cells below this are dropped from the start [g/cm^3]
                    (default: 1.5 times the simulation's density floor).
  rho_remnant (float): upper density threshold excluding a remnant NS [g/cm^3].
  bound_criterion (str): 'bernoulli' or 'geodesic' to separate the ejecta from the disk.
  r_exclude (float): exclude r < this around the BH [code units] (default: the AH radius).
  center (list): center of the compact object, without a tracker file.
  r_disk_max (float): outer cylindrical radius of the disk [code units].
  nbins (int): number of radial bins of the profiles.
  rmax (float): outer edge of the radial profiles [code units].
  parker_dir (str): direction of the Parker/Newcomb derivatives, 'z' or 'r'.
  parker_eps (float): mask the criteria where the gradients along n times dz fall below this.
  parker_rmax (float): outer spherical radius of the Parker profiles (default: rmax).
  parker_smooth (int): box-smoothing width in cells before differencing (1 = none).
  n_workers (int): number of worker processes.
  overwrite (bool): reprocess snapshots already in disk.h5.
  print_memory (bool): print the peak memory usage of the workers.

  Returns:
  None.
  """
  streams = scan(dump_dirs(simpath, source, batchtools), source, jobname)
  snaps = find(streams, FIELDS, volume=source == "sph")
  if drop_first_bins is not None:
    snaps = [s for s in snaps if int(s.tag) >= drop_first_bins]
  if not snaps:
    raise RuntimeError("No complete disk snapshot found!")

  os.makedirs(outdir, exist_ok=True)
  path = Path(outdir, OUTPUT_FILE)
  if not overwrite and path.is_file():
    with h5py.File(path, "r") as f:
      done = {k for k, g in f.items() if g.attrs.get("complete", False)}
    skipped = [s for s in snaps if s.tag in done]
    if skipped:
      print(f"{_style('$', _DIM)} Skipping {_style(len(skipped), _BOLD)} snapshots already in {_style(path, _CYAN)} (--overwrite to redo)")
      snaps = [s for s in snaps if s.tag not in done]
    if not snaps:
      print(f"{_style('$', _DIM)} Nothing left to do.")
      return

  eos = EOSTable(eos_table)
  trackers = {}
  if isinstance(tracker, (str, Path)):
    stem = Path(tracker).name.rsplit(".co_", 1)[0]
    trackers = {0: Tracker.from_file(tracker).tracker_data[0]}
    for f in sorted(Path(tracker).parent.glob(f"{stem}.co_*.txt")):
      ico = f.stem.rsplit(".co_", 1)[-1]
      if ico.isdigit() and int(ico) not in trackers and f != Path(tracker):
        trackers[int(ico)] = Tracker.from_file(f, int(ico)).tracker_data[int(ico)]
  elif tracker is not None:
    trackers = dict(tracker.tracker_data or {})
  if isinstance(horizon, (str, Path)):
    horizon = HorizonFinder.from_file(horizon)
  horizon_data = horizon.horizon_data if horizon is not None else None
  parker_rmax = rmax if parker_rmax is None else parker_rmax

  with h5py.File(path, "a") as f:
    f.attrs.update({
      "source": source, "rho_cut_g_cm3": rho_cut, "rho_remnant_g_cm3": rho_remnant,
      "bound_criterion": bound_criterion,
      "r_disk_max": np.nan if r_disk_max is None else r_disk_max,
      "nbins": nbins, "rmax": rmax, "parker_dir": parker_dir, "parker_eps": parker_eps,
      "parker_rmax": parker_rmax, "parker_smooth": parker_smooth,
      "L_cm": L_UNIT, "T_s": T_UNIT, "rho_g_cm3": RHO_UNIT, "P_erg_cm3": P_UNIT,
      "B_G": B_UNIT, "J_cgs": J_UNIT,
    })

  n_workers = n_workers or default_workers()
  worker_args = [(snap, rho_cut, rho_keep, rho_remnant, bound_criterion, r_exclude, center,
                  r_disk_max, nbins, rmax, parker_dir, parker_eps, parker_rmax,
                  parker_smooth, print_memory) for snap in snaps]
  print(f"{_style('$', _DIM)} Processing {_style(len(worker_args), _BOLD)} snapshots with n_worker={_style(n_workers, _BOLD)}...")
  for res in pool_imap(_process_snapshot_disk, worker_args, n_workers,
                       initializer=_init_disk_worker,
                       initargs=(eos, trackers, horizon_data), progress=True):
    _write_snapshot(path, res)
  print(f"{_style('$', _DIM)} All outputs saved to {_style(path, _CYAN)}")


# =============================================================
# Plotting.
# =============================================================
SCALAR_PANELS = [
  (r"$M_\mathrm{disk}$ [$M_\odot$]", False, (("M_MSUN_CGS", None),)),
  (r"$\langle Y_e\rangle$", False, (("Ye_mean", None),)),
  (r"$\langle T\rangle$ [MeV]", False, (("T_mean_MeV", None),)),
  (r"length [$M_\odot$]", False, (("Rcyl_mean", r"$\langle R\rangle$"),
                                  ("z_rms", r"$z_\mathrm{rms}$"))),
  (r"$B$ [G]", True, (("B_rms_G", r"$B_\mathrm{rms}$"), ("B_max_G", r"$B_\mathrm{max}$"))),
  (r"$Q_z$ (median)", True, (("Q_z_pct", None),), 10.0),
  (r"$Q_\phi$ (median)", True, (("Q_phi_pct", None),), 20.0),
  (r"$\beta^{-1}$ (median)", True, (("betainv_pct", None),)),
]

HIST_PANELS = [
  ("Ye", r"$Y_e$", False),
  ("entropy_kB", r"$s$ [$k_B$/baryon]", False),
  ("T_MeV", r"$T$ [MeV]", True),
  ("dz_m", r"$\Delta z$ [m]", True),
]

PROFILE_PANELS = [
  ("Sigma_g_cm2", r"$\Sigma$ [g cm$^{-2}$]", True),
  ("rho_mean_g_cm3", r"$\rho$ [g cm$^{-3}$]", True),
  ("Ye_mean", r"$Y_e$", False),
  ("T_mean_MeV", r"$T$ [MeV]", True),
  ("H_over_R", r"$H/R$", False),
  ("Omega_rad_s", r"$\Omega$ [rad s$^{-1}$]", True),
]
PARKER_CURVES = [("P_f_unstable", r"$\mathcal{P} < 0$"), ("N_f_unstable", r"$\mathcal{N}_u < 0$")]
PURPLE         = "#8E6BBF"
SCALAR_COLORS  = [COLORS[i] for i in (2, 7, 4, 6, 8, 1, 5, 0)] + [PURPLE, COLORS[9]]
HIST_COLORS    = {q: c for (q, _, _), c in zip(HIST_PANELS, [COLORS[i] for i in (2, 7, 4, 8)])}
PROFILE_COLORS = {key: c for (key, _, _), c in
                  zip(PROFILE_PANELS, [COLORS[i] for i in (2, 7, 4, 8)] + [PURPLE, COLORS[6]])}
Q_CURVES = [("Q_z_p50", r"$Q_z$", 10.0), ("Q_phi_p50", r"$Q_\phi$", 20.0)]

PARKER_SPACETIME_PANELS = [
  ("P_p50", r"$\mathcal{P}$ (median)", "RdBu_r", Normalize, (-0.5, 0.5), True),
  ("N_p50", r"$\mathcal{N}_u$ (median)", "RdBu_r", Normalize, (-1.0, 1.0), True),
  ("betainv_mean", r"$\langle\beta^{-1}\rangle_V$", "viridis", LogNorm, (1.0e-6, 1.0e1), False),
]
PARKER_RHO_STYLES = ["dotted", "dashdot", "dashed", "solid"]
PARKER_RHO_LEVELS = [1.0e9, 1.0e10, 1.0e11, 1.0e12]
MASK_COLOR = "0.6"
FRAME_DPI  = 100


def _load(outdir: str) -> list[dict]:
  """
  Every complete snapshot of disk.h5, sorted by time.

  Parameters:
  outdir (str): Disk analysis directory.

  Returns:
  list of {'snap', 'time', 'scalars', 'hist', 'jrho', 'cylindrical', 'parker'}.
  """
  path = Path(outdir, OUTPUT_FILE)
  if not path.is_file():
    return []
  out = []
  with h5py.File(path, "r") as f:
    for name, g in f.items():
      if not g.attrs.get("complete", False):
        continue
      hist = g["histograms"]
      out.append({
        "snap": name,
        "time": float(g.attrs["time_code"]),
        "scalars": {k: v[()] for k, v in g["scalars"].items()},
        "hist": {k: (hist[k]["edges"][:], hist[k]["mass"][:]) for k in hist if k != "jrho"},
        "jrho": {k: v[:] for k, v in hist["jrho"].items()},
        "cylindrical": {k: v[:] for k, v in g["profiles/cylindrical"].items()},
        "parker": {k: v[:] for k, v in g["profiles/parker"].items()},
      })
  return sorted(out, key=lambda d: d["time"])


def _common_grid(data: list[dict], group: str, key: str) -> np.ndarray:
  """
  Log-spaced radii covering the profile grids of all snapshots.

  Parameters:
  data (list): Snapshots from _load.
  group (str): 'cylindrical' or 'parker'.
  key (str): Radius column, 'R_mid' or 'r_mid'.

  Returns:
  The common grid.
  """
  r = [d[group][key] for d in data]
  return np.geomspace(min(x[0] for x in r), max(x[-1] for x in r), max(x.size for x in r))


def _resample(d: dict, group: str, key: str, col: str, grid: np.ndarray) -> np.ndarray:
  """
  One profile column of a snapshot on the common grid.

  Parameters:
  d (dict): Snapshot from _load.
  group (str): 'cylindrical' or 'parker'.
  key (str): Radius column.
  col (str): Profile column.
  grid (np.ndarray): Common grid.

  Returns:
  The column on grid (NaN outside the snapshot's grid).
  """
  return np.interp(np.log(grid), np.log(d[group][key]), d[group][col], left=np.nan, right=np.nan)


def _ylim(data: list[dict], get, logy: bool) -> tuple[float, float] | None:
  """
  Fixed y-limits from the maximum over all snapshots.

  Parameters:
  data (list): Snapshots from _load.
  get (Callable): Snapshot -> values.
  logy (bool): Logarithmic axis.

  Returns:
  (ymin, ymax), or None without positive values.
  """
  vals = np.concatenate([np.ravel(get(d)) for d in data])
  vmax = vals[np.isfinite(vals)].max(initial=0.0)
  if vmax <= 0:
    return None
  return (vmax * 1e-6, vmax * 1.5) if logy else (0.0, vmax * 1.1)


def _scalar(data: list[dict], key: str) -> np.ndarray:
  """
  Time series of a scalar; the median for the percentile scalars.

  Parameters:
  data (list): Snapshots from _load.
  key (str): Scalar name.

  Returns:
  The values over the snapshots.
  """
  out = []
  for d in data:
    v = np.atleast_1d(d["scalars"].get(key, np.nan)).astype(float)
    out.append(v[v.size // 2])
  return np.asarray(out)


def _plot_scalars(data: list[dict], t: np.ndarray, xlabel: str, outfile: Path) -> None:
  """
  The most important disk scalars over time.

  Parameters:
  data (list): Snapshots from _load.
  t (np.ndarray): Plot times [ms].
  xlabel (str): Time axis label.
  outfile (Path): Output figure.

  Returns:
  None.
  """
  fig, axes = plt.subplots(4, 2, figsize=(14, 10), sharex=True)
  fig.subplots_adjust(hspace=0.06, wspace=0.3)
  colors = iter(SCALAR_COLORS)
  for ax, (label, logy, curves, *threshold) in zip(axes.flat, SCALAR_PANELS):
    for key, name in curves:
      ax.plot(t, _scalar(data, key), color=next(colors), marker="o", ms=3, label=name)
    for q in threshold:
      ax.axhline(q, color="0.4", ls="--", lw=1.0)
    if len(curves) > 1:
      ax.legend(frameon=False)
    if logy:
      ax.set_yscale("log")
    else:
      ax.ticklabel_format(axis="y", useOffset=False)
    ax.set_ylabel(label)
  axes[3, 0].set_xlabel(xlabel)
  axes[3, 1].set_xlabel(xlabel)
  if t.size > 1:
    axes[0, 0].set_xlim(t[0], t[-1])
  savefig(fig, outfile, tight=False)


def _plot_parker_spacetime(data: list[dict], t: np.ndarray, tlabel: str, outfile: Path) -> None:
  """
  r-t diagrams of P, N_u and 1/beta over all polar angles (cf. Fig. 7 of Jiang et al. 2025).

  Parameters:
  data (list): Snapshots from _load.
  t (np.ndarray): Plot times [ms].
  tlabel (str): Time axis label.
  outfile (Path): Output figure.

  Returns:
  None.
  """
  if len(data) < 2:
    print(f"  {_style('$', _DIM)} Fewer than two snapshots; skipping the Parker spacetime diagram.")
    return
  r = _common_grid(data, "parker", "r_mid")
  grid = lambda col: np.asarray([_resample(d, "parker", "r_mid", col, r) for d in data])
  rho = grid("rho_mean_g_cm3")

  fig, axes = plt.subplots(1, len(PARKER_SPACETIME_PANELS), sharey=True,
                           figsize=(6.0 * len(PARKER_SPACETIME_PANELS), 6.0))
  for ax, (key, label, cmap_name, norm_cls, vrange, zero) in zip(axes, PARKER_SPACETIME_PANELS):
    Z = np.ma.masked_invalid(grid(key))
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(MASK_COLOR)
    im = ax.pcolormesh(r, t, Z, norm=norm_cls(*vrange), cmap=cmap, shading="nearest",
                       rasterized=True)
    if zero:
      ax.contour(r, t, Z.filled(np.nan), levels=[0.0], colors="w", linewidths=1.0)
    if np.isfinite(rho).any():
      with np.errstate(divide="ignore", invalid="ignore"):
        ax.contour(r, t, np.log10(rho), levels=np.log10(PARKER_RHO_LEVELS), colors="cyan",
                   linestyles=PARKER_RHO_STYLES, linewidths=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"$r$ [$M_\odot$]")
    fig.colorbar(im, ax=ax, orientation="horizontal", location="top", extend="both",
                 pad=0.02, label=label)
  axes[0].set_ylabel(tlabel)
  savefig(fig, outfile, tight=False)


def _frames_histograms(data: list[dict], t: np.ndarray, t_name: str, folder: Path) -> None:
  """
  One frame of the disk mass histograms per snapshot, on fixed axes.

  Parameters:
  data (list): Snapshots from _load.
  t (np.ndarray): Plot times [ms].
  t_name (str): Name of the time axis.
  folder (Path): Frame folder.

  Returns:
  None.
  """
  folder.mkdir(parents=True, exist_ok=True)
  panels = [p for p in HIST_PANELS
            if any(q == p[0] and np.any(d["hist"][q][1] > 0) for d in data for q in d["hist"])]
  ncols = 2 if len(panels) == 4 else len(panels)
  nrows = -(-len(panels) // ncols)
  ylim = {q: _ylim(data, lambda d, q=q: d["hist"][q][1] if q in d["hist"] else np.nan, True)
          for q, _, _ in panels}
  xlim = {q: next((d["hist"][q][0][[0, -1]] for d in data if q in d["hist"])) for q, _, _ in panels}
  for n, (d, ti) in enumerate(zip(data, t)):
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), layout="constrained",
                             squeeze=False)
    for ax, (q, label, logx) in zip(axes.flat, panels):
      if q in d["hist"]:
        edges, mass = d["hist"][q]
        ax.stairs(mass, edges, color=HIST_COLORS[q], lw=1.5)
      ax.set(xlabel=label, yscale="log", xlim=xlim[q])
      if logx:
        ax.set_xscale("log")
      if ylim[q] is not None:
        ax.set_ylim(*ylim[q])
    for ax in axes[:, 0]:
      ax.set_ylabel(r"$M_\mathrm{disk}$ [$M_\odot$]")
    fig.suptitle(rf"{t_name} = {ti:.2f} ms")
    fig.savefig(folder / f"disk_histograms_{n:05d}.png", dpi=FRAME_DPI)
    plt.close(fig)


def _frames_jrho(data: list[dict], t: np.ndarray, t_name: str, folder: Path) -> None:
  """
  One frame of the j-rho histograms per snapshot, with a fixed color scale.

  Parameters:
  data (list): Snapshots from _load.
  t (np.ndarray): Plot times [ms].
  t_name (str): Name of the time axis.
  folder (Path): Frame folder.

  Returns:
  None.
  """
  folder.mkdir(parents=True, exist_ok=True)
  vmax = max(d["jrho"][k].max() for d in data for k in ("top_ext", "bot_ext"))
  norm = LogNorm(vmin=JRHO_THRESHOLD, vmax=max(vmax, 10.0 * JRHO_THRESHOLD))
  cmap = plt.get_cmap("magma").copy()
  cmap.set_under("0.75")
  inner = ListedColormap(["lightskyblue"])
  handles = [Line2D([0], [0], color="g", ls="--", label=r"$j = a\rho$"),
             Patch(facecolor="lightskyblue", label=rf"$r < {JRHO_R_INT_KM:g}$ km")]

  for n, (d, ti) in enumerate(zip(data, t)):
    h = d["jrho"]
    a = float(_scalar([d], "j_mean")[0]) * JSPEC_UNIT
    fig, axs = plt.subplots(2, sharex=True, figsize=(7, 9), layout="constrained",
                            gridspec_kw={"height_ratios": [2, 1]})
    for ax, part, ybins in ((axs[0], "top", h["j_edges"]), (axs[1], "bot", h["jspec_edges"])):
      im = ax.pcolormesh(h["rho_edges"], ybins, np.where(h[f"{part}_ext"] > 0, h[f"{part}_ext"], np.nan).T,
                         norm=norm, cmap=cmap, shading="auto", rasterized=True)
      ax.pcolormesh(h["rho_edges"], ybins, np.where(h[f"{part}_int"] > 0, 1.0, np.nan).T,
                    cmap=inner, alpha=0.6, shading="auto", rasterized=True)
      ax.set_xscale("log")
      ax.set_xlim(h["rho_edges"][0], h["rho_edges"][-1])
      ax.set_ylim(ybins[0], ybins[-1])
    axs[0].set_yscale("log")
    axs[0].set_ylabel(r"$j$ [g cm$^{-1}$ s$^{-1}$]")
    axs[1].set_xlabel(r"$\rho$ [g cm$^{-3}$]")
    axs[1].set_ylabel(r"$j/\rho$ [$10^{16}$ cm$^2$ s$^{-1}$]")
    if np.isfinite(a):
      axs[0].plot(h["rho_edges"], a * h["rho_edges"], "g--")
      axs[1].axhline(a * 1.0e-16, color="g", ls="--")
    axs[0].legend(handles=handles, loc="upper left", frameon=False, fontsize=12)
    fig.colorbar(im, ax=axs, location="top", aspect=40, extend="min", label="mass fraction")
    fig.suptitle(rf"{t_name} = {ti:.2f} ms")
    fig.savefig(folder / f"disk_jrho_{n:05d}.png", dpi=FRAME_DPI)
    plt.close(fig)


def _frames_profiles(data: list[dict], t: np.ndarray, t_name: str, folder: Path) -> None:
  """
  One frame of the radial and Parker profiles per snapshot, on fixed axes.

  Parameters:
  data (list): Snapshots from _load.
  t (np.ndarray): Plot times [ms].
  t_name (str): Name of the time axis.
  folder (Path): Frame folder.

  Returns:
  None.
  """
  folder.mkdir(parents=True, exist_ok=True)
  R = _common_grid(data, "cylindrical", "R_mid")
  r = _common_grid(data, "parker", "r_mid")
  ylim = {key: _ylim(data, lambda d, key=key: d["cylindrical"][key], logy)
          for key, _, logy in PROFILE_PANELS}
  ylim["Q"] = _ylim(data, lambda d: np.concatenate([d["cylindrical"][k] for k, _, _ in Q_CURVES]), True)
  mosaic = [[k for k, _, _ in PROFILE_PANELS[:4]], [k for k, _, _ in PROFILE_PANELS[4:]] + ["Q", "parker"]]

  for n, (d, ti) in enumerate(zip(data, t)):
    fig, axes = plt.subplot_mosaic(mosaic, figsize=(20, 9), layout="constrained")
    for key, label, logy in PROFILE_PANELS:
      ax = axes[key]
      ax.plot(R, _resample(d, "cylindrical", "R_mid", key, R), color=PROFILE_COLORS[key])
      ax.set(xscale="log", xlim=(R[0], R[-1]), xlabel=r"$R$ [$M_\odot$]", ylabel=label)
      if logy:
        ax.set_yscale("log")
      if ylim[key] is not None:
        ax.set_ylim(*ylim[key])
    ax = axes["Q"]
    for i, (key, label, threshold) in enumerate(Q_CURVES):
      ax.plot(R, _resample(d, "cylindrical", "R_mid", key, R), color=COLORS[i], label=label)
      ax.axhline(threshold, color=COLORS[i], ls="--", lw=1.0)
    ax.set(xscale="log", yscale="log", xlim=(R[0], R[-1]), xlabel=r"$R$ [$M_\odot$]",
           ylabel=r"$Q$ (median)")
    if ylim["Q"] is not None:
      ax.set_ylim(*ylim["Q"])
    ax.legend(frameon=False, loc="upper right")
    ax = axes["parker"]
    for i, (key, label) in enumerate(PARKER_CURVES):
      ax.plot(r, _resample(d, "parker", "r_mid", key, r), color=COLORS[i], label=label)
    ax.set(xscale="log", xlim=(r[0], r[-1]), ylim=(0.0, 1.0), xlabel=r"$r$ [$M_\odot$]",
           ylabel="unstable volume fraction")
    ax.legend(frameon=False, loc="upper right")
    fig.suptitle(rf"{t_name} = {ti:.2f} ms")
    fig.savefig(folder / f"disk_profiles_{n:05d}.png", dpi=FRAME_DPI)
    plt.close(fig)


@mpl.rc_context(STYLE)
def plot(outdir: str, t_merger: float | None = None, fps: int = 12, stride: int = 1) -> None:
  """
  Plot the disk scalars and the Parker spacetime diagram, and render the movies of the
  histograms, the j-rho histograms and the profiles (their frames are deleted).

  Parameters:
  outdir (str): Disk analysis directory; the outputs go there too.
  t_merger (float): Merger time [M_sun]; the time axis is then t - t_merger [ms].
  fps (int): Frames per second of the movies.
  stride (int): Use every stride-th snapshot in the movies.

  Returns:
  None.
  """
  data = _load(outdir)
  if not data:
    print(f"  {_style('$', _DIM)} No disk output found; skipping.")
    return
  t_ms, xlabel = time_axis(t_merger)
  t = t_ms(np.array([d["time"] for d in data]))
  t_name = xlabel.removesuffix(" [ms]")

  _plot_scalars(data, t, xlabel, Path(outdir, "disk_scalars.png"))
  _plot_parker_spacetime(data, t, xlabel, Path(outdir, "disk_parker_spacetime.png"))

  frames = Path(tempfile.mkdtemp(prefix=".frames_", dir=outdir))
  try:
    _frames_histograms(data, t, t_name, frames / "histograms")
    _frames_jrho(data, t, t_name, frames / "jrho")
    _frames_profiles(data, t, t_name, frames / "profiles")
    make_movies(frames, Path(outdir), prefix="disk", fps=fps, stride=stride, delete_frames=True)
  finally:
    shutil.rmtree(frames, ignore_errors=True)


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  Command-line entry point of the disk analysis.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  None.
  """
  ap = argparse.ArgumentParser(
      description="Post-merger disk diagnostics for AthenaK data.",
      formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  ap.add_argument("--simpath", "--bindir", dest="simpath", default=None,
                  help="simulation directory holding the output-XXXX segments, "
                       "or (with --no-batchtools) the directory of the dumps")
  ap.add_argument("--batchtools", action=argparse.BooleanOptionalAction, default=True,
                  help="search the dumps in <simpath>/output-XXXX/{bin,sph}; "
                       "--no-batchtools searches <simpath>[/bin or /sph] only")
  ap.add_argument("--source", choices=("bin", "sph"), default="bin",
                  help="3D bin dumps or an sph volume around the black hole")
  ap.add_argument("--jobname", default=None,
                  help="only use dumps named <jobname>.* [default: all]")
  ap.add_argument("--drop-first-bins", default=None, type=int,
                  help="Drop snapshots whose counter is below this (inspiral).")
  ap.add_argument("--eos-table", default=None,
                  help="CompOSE .h5 used by the run (for h and entropy)")
  ap.add_argument("--tracker", default=None, help="path to the tracker file")
  ap.add_argument("--horizon", default=None, help="path to the horizon file")
  ap.add_argument("--outdir", required=True, help="where to write the results")

  ap.add_argument("--rho-cut", type=float, default=1.0e6,
                  help="disk lower density threshold [g/cm^3]")
  ap.add_argument("--rho-keep", type=float, default=None,
                  help="cells below this are dropped up front [g/cm^3] "
                       "[default: 1.5 x the run's dfloor]")
  ap.add_argument("--rho-remnant", type=float, default=1.0e13,
                  help="upper density threshold excluding a remnant NS [g/cm^3]")
  ap.add_argument("--bound-criterion", choices=("bernoulli", "geodesic"),
                  default="bernoulli",
                  help="which criterion separates the disk from the ejecta")
  ap.add_argument("--r-exclude", type=float, default=None,
                  help="exclude r < this (code units) around the BH "
                       "[default: the AH radius from the horizon-finder]")
  ap.add_argument("--center", type=float, nargs=3, default=None,
                  metavar=("X", "Y", "Z"), help="Centre of compact object")
  ap.add_argument("--r-disk-max", type=float, default=None,
                  help="optional outer cylindrical radius for the disk [code units]; "
                       "without it the bound tidal tail counts as disk")
  ap.add_argument("--nbins", type=int, default=64, help="number of radial bins")
  ap.add_argument("--rmax", type=float, default=1000.0,
                  help="outer edge of the radial profiles [code units]")
  ap.add_argument("--parker-dir", choices=("z", "r"), default="z",
                  help="direction of the Parker/Newcomb derivatives: z (away from the "
                       "midplane) or r (radially from the BH, as in Jiang et al. 2025)")
  ap.add_argument("--parker-eps", type=float, default=1.0e-3,
                  help="mask the Parker/Newcomb criteria where the gradients along n "
                       "times dz fall below this")
  ap.add_argument("--parker-rmax", type=float, default=None,
                  help="outer spherical radius of the Parker profiles [code units] "
                       "[default: --rmax]")
  ap.add_argument("--parker-smooth", type=int, default=3,
                  help="box-smoothing width in cells before differencing (1 = none)")

  ap.add_argument("--n-workers", type=int, default=None,
                  help="Worker processes for the snapshot loop. "
                       "Default: min(8, cpu_count()).")
  ap.add_argument("--overwrite", action="store_true",
                  help="Reprocess snapshots already in <outdir>/disk.h5. "
                       "By default they are skipped.")
  ap.add_argument("--print-memory", action="store_true", help="print peak memory usage by workers")

  ap.add_argument("--plot", action="store_true", help="Plot after the analysis.")
  ap.add_argument("--plot-only", action="store_true",
                  help="Skip the analysis and plot the existing disk.h5 in --outdir.")
  ap.add_argument("--t-merger", type=float, default=None,
                  help="Merger time [M_sun]; the plots then use t - t_merger.")
  ap.add_argument("--fps", type=int, default=12, help="Frames per second of the movies.")
  ap.add_argument("--stride", type=int, default=1, help="Use every stride-th snapshot in the movies.")
  args = ap.parse_args(argv)

  if not args.plot_only:
    if args.simpath is None or args.eos_table is None:
      ap.error("--simpath and --eos-table are required unless --plot-only is given!")
    analyze(args.simpath, args.outdir, args.eos_table, batchtools=args.batchtools,
            source=args.source, jobname=args.jobname, drop_first_bins=args.drop_first_bins,
            tracker=args.tracker, horizon=args.horizon, rho_cut=args.rho_cut,
            rho_keep=args.rho_keep, rho_remnant=args.rho_remnant,
            bound_criterion=args.bound_criterion, r_exclude=args.r_exclude,
            center=args.center, r_disk_max=args.r_disk_max, nbins=args.nbins,
            rmax=args.rmax, parker_dir=args.parker_dir, parker_eps=args.parker_eps,
            parker_rmax=args.parker_rmax, parker_smooth=args.parker_smooth,
            n_workers=args.n_workers, overwrite=args.overwrite,
            print_memory=args.print_memory)
  if args.plot or args.plot_only:
    plot(args.outdir, t_merger=args.t_merger, fps=args.fps, stride=args.stride)


if __name__ == "__main__":
  main()
