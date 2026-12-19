"""Ejecta + neutrino analysis from surfaces."""

# Analysis of AthenaK's spherical-surface extraction output (file_type = sph):
# what crosses the extraction sphere.
import glob

from kplot.sphere import ejecta, neutrinos, poynting
from kplot.system.waveforms import Waveform

SIMPATH = "/path/to/sim"          # parent dir holding the output-XXXX segments
EOS_TABLE = "/path/to/DD2.h5"     # PyCompOSE HDF5 table matching the simulation EOS
OUTPUT_DIR = f"{SIMPATH}/analysis"
RADIUS = 300.0                    # GW extraction radius [M_sun]
RADII = (300.0, 400.0)            # sph extraction radii [M_sun], one group each in the .h5
JOBNAME = "bns"                   # AthenaK job name prefixing the VTK files

# All output-XXXX/sph segments are analysed together as one run.
sph_dirs = sorted(glob.glob(f"{SIMPATH}/output-*/sph"))

# --- Step 0: merger time from the peak of |psi4_22|^2 of the GW (2,2) mode ---
# The ejecta window and the plots are all referenced to this time.
# Without a merger the ejecta step is skipped.
wave = Waveform(SIMPATH, RADIUS)
wave.merger_time()
wave.write_merger_time(f"{OUTPUT_DIR}/merger_time.txt")

# --- Step 1: ejecta (mass flux, v_inf / theta / Y_e / s distributions) ---
# Only the first T_POST_MS after the merger enter the histograms and scalars.
T_POST_MS = 25.0
if wave.t_merger is not None:
  ejecta.analyze(
    sph_dirs,
    EOS_TABLE,
    OUTPUT_DIR,
    radii=RADII,
    jobname=JOBNAME,
    dfloor=3e-15,      # density floor used in the simulation [code units]
    t_merger=wave.t_merger,
    t_post_ms=T_POST_MS,
    n_workers=8,       # login node: keep <= 4; compute node: the core count
  )
  ejecta.plot(OUTPUT_DIR, wave.t_merger)

# --- Step 2: neutrinos (M1 luminosities + mean energies per species) ---
# Needs rad_m1_moments sph output at the same radii.
neutrinos.analyze(
  sph_dirs,
  OUTPUT_DIR,
  radii=RADII,
  t_merger=wave.t_merger,
  jobname=JOBNAME,
  n_workers=8,
)
neutrinos.plot(OUTPUT_DIR, wave.t_merger)

# --- Step 3: Poynting flux (luminosity + hemisphere movie) ---
poynting.analyze(
  sph_dirs,
  OUTPUT_DIR,
  radii=RADII,
  jobname=JOBNAME,
  n_workers=8,
)
poynting.plot(OUTPUT_DIR, wave.t_merger)
