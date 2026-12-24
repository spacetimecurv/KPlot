"""
Wrapper script that automatically runs the pipelines in 
'system', 'sphere', and 'volume' for one simulation. 
For 'system', plots will be automatically created 
with a fixed layout.
"""

# ========================================================
# Modules.
# ========================================================
# Built-in libraries.
import configparser
from pathlib import Path

# Third-party libraries.
from watpy.wave.gwutils import ret_time

# KPlot utility.
from kplot.sphere import butterfly, ejecta, mad, neutrinos, poynting
from kplot.system.history import History
from kplot.system.horizon import HorizonFinder
from kplot.system.plotter import SystemPlotter
from kplot.system.tracker import Tracker
from kplot.system.waveforms import Waveform
from kplot.utils.catalog import dump_dirs
from kplot.utils.cli import get_opt
from kplot.utils.movie import make_movies
from kplot.utils.timer import Timer
from kplot.volume import disk, spectra


# ========================================================
# Main.
# ========================================================
if __name__ == '__main__':
  # -------------------------------------------------
  # 1. Set up the ConfigParser.
  clock = Timer()
  config = Path(__file__).parent.resolve() / "config.ini" 
  if not config.is_file():
    raise SystemExit("'config.ini' does not exist next to run_all.py! Copy it "
                     "over from 'config.example.ini'...")
  cp = configparser.ConfigParser(delimiters=("=",), interpolation=None,
                                 inline_comment_prefixes=("#", ";"))
  cp.optionxform = str # keep case
  with open(config) as f:
    cp.read_file(f)

  for name in ("waveform", "horizon", "history", "tracker", "plotter", 
               "plotter-sections", "surface", "butterfly", "mad", "disk", "spectra"):
    if not cp.has_section(name):
      cp.add_section(name) # uses the defaults
  
  # -------------------------------------------------
  # 2. Read the base parameters.
  simpath = Path(cp["base"].get("simpath"))
  batch   = get_opt(cp["base"], "batchtools", bool, default=True)
  jobname = cp["base"].get("jobname")
  eos_tab = cp["base"].get("eos_table")
  n_work  = get_opt(cp["base"], "n_workers", int, default=1)

  # -------------------------------------------------
  # 3. Create output directory.
  outdir = simpath / "diagnostics"
  outdir.mkdir(parents=True, exist_ok=True)
  clock.lap("Setup")

  # -------------------------------------------------
  # 4. Waveform data.
  print("-- 1. Gravitational waveform and kick ---------------------------")
  wave_out    = outdir / "wave"
  wave_out.mkdir(parents=True, exist_ok=True)
  wave_radius = get_opt(cp["waveform"], "radius", float, default=300.0)
  wave_madm   = get_opt(cp["waveform"], "madm", float)
  wave_jang   = get_opt(cp["waveform"], "jang", float)
  wave        = Waveform(simpath, wave_radius, wave_madm, wave_jang, batch)
  floats = lambda v: tuple(float(x) for x in v.strip("()[] ").split(","))

  t_merger = None
  if wave_madm is None or wave_jang is None:
    print(f"  Skipping waveform: set 'madm' and 'jang' in config.ini!")
  elif wave.psi4_data is not None:
    wave.merger_time()
    if wave.t_merger is not None:
      t_merger = ret_time(wave.t_merger, wave_radius, wave_madm)
    wave.plot_strain(wave_out)
    wave.compute_kick(
      wave_out,
      insp_range=get_opt(cp["waveform"], "insp_range", floats, default=(0.5, 0.25))
    )
  clock.lap("Waveform")

  # -------------------------------------------------
  # 5. Horizon data.
  print("\n-- 2. Horizon ---------------------------------------------------")
  horizon_out   = outdir / "horizon"
  horizon_out.mkdir(parents=True, exist_ok=True)
  horizon_index = get_opt(cp["horizon"], "index", int, default=0)
  horizon_mbh   = get_opt(cp["horizon"], "mbh", float)
  horizon_chibh = get_opt(cp["horizon"], "chibh", float)
  horizon = HorizonFinder(simpath, jobname, horizon_index, batch)
  horizon.plot_horizon(horizon_out, t_merger, horizon_mbh, horizon_chibh) 
  clock.lap("Horizon")

  # -------------------------------------------------
  # 6. History data.
  print("\n-- 3. History ---------------------------------------------------")
  history_out = outdir / "history"
  history_out.mkdir(parents=True, exist_ok=True)
  history_kind = get_opt(cp["history"], "kind", lambda v: [x.strip() for x in v.split(",")], default=[])
  for k in history_kind:
    history = History(simpath, jobname, k, batch)
    history.plot_history(history_out, t_merger)
  clock.lap("History")

  # -------------------------------------------------
  # 7. Tracker data and eccentricity.
  print("\n-- 4. Tracker and Eccentricity ----------------------------------")
  tracker_out = outdir / "tracker"
  tracker_out.mkdir(parents=True, exist_ok=True)
  tracker = Tracker(simpath, jobname, batch)
  tracker.plot_tracker(tracker_out)

  # Eccentricity.
  tracker.calc_eccentricity(
    output_path=tracker_out,
    d_range=get_opt(cp["tracker"], "d_range", floats, default=(0.95, 0.7))
  )
  clock.lap("Tracker")

  # -------------------------------------------------
  # 8. 2D slices.
  print("\n-- 5. 2D slices -------------------------------------------------")
  fig_out = outdir / "slices"
  fig_out.mkdir(parents=True, exist_ok=True)

  # Initiate the plotter.
  plotter = SystemPlotter(
    simpath=simpath,
    figpath=fig_out,
    jobname=jobname,
    batchtools=batch,
    units=get_opt(cp["plotter"], "units", str, default="cgs"),
    time_units=get_opt(cp["plotter"], "time_units", str, default="ms"),
    temp_units=get_opt(cp["plotter"], "temp_units", str, default="MeV"),
    temp_offset=get_opt(cp["plotter"], "temp_offset", float, default=0.0),
    plane=get_opt(cp["plotter"], "plane", str, default="xy"),
    companion=get_opt(cp["plotter"], "companion", str, default="xz"),
    plot_contours=get_opt(cp["plotter"], "plot_contours", bool, default=False),
    dens_contours=get_opt(cp["plotter"], "dens_contours", floats, default=(1e9, 1e10, 1e11)),
    domain=get_opt(cp["plotter"], "domain", floats, default=(-100.0, 100.0)),
    show_grid=get_opt(cp["plotter"], "show_grid", bool, default=False),
    show_trackers=get_opt(cp["plotter"], "show_tracker", bool, default=False),
    show_horizon=get_opt(cp["plotter"], "show_horizon", bool, default=False),
    skip_existing=get_opt(cp["plotter"], "skip_existing", bool, default=True),
    show_path=get_opt(cp["plotter"], "show_path", bool, default=False),
    path_length=get_opt(cp["plotter"], "path_length", float, default=None),
    path_fade=get_opt(cp["plotter"], "path_fade", bool, default=False),
    show_marker=get_opt(cp["plotter"], "show_marker", bool, default=False),
    zoom_domain=get_opt(cp["plotter"], "zoom_domain", floats, default=None),
    t_merger=t_merger,
  )
  
  # Run the plotter sections.
  if plotter.output_dirs:
    plotter.run([f"{name}={spec}" for name, spec in cp["plotter-sections"].items()])

  # Make the movies.
  make_movies(
    fig_out,
    fig_out / "movies",
    prefix=simpath.resolve().name,
    fps=get_opt(cp["plotter"], "movie_fps", int, default=12),
    stride=get_opt(cp["plotter"], "movie_stride", int, default=1),
    delete_frames=get_opt(cp["plotter"], "delete_frames", bool, default=False),
  )
  clock.lap("2D slices")
  
  # -------------------------------------------------
  # 9. Ejecta data.
  print("\n-- 6. Ejecta ----------------------------------------------------")
  sph_dirs = dump_dirs(str(simpath), "sph", batch)
  radii    = get_opt(cp["surface"], "radius", floats, default=(300.0,))
  rel_tol  = get_opt(cp["surface"], "rel_tol", float, default=0.05)
  ejecta_out = outdir / "surface" / "ejecta"
  ejecta_out.mkdir(parents=True, exist_ok=True)
  if not eos_tab or not sph_dirs:
    print("  Skipping ejecta: needs 'eos_table' in config.ini and sph data!")
  else:
    try:
      ejecta.analyze(
        sph_dirs,
        eos_table=eos_tab,
        output_dir=ejecta_out,
        radii=radii,
        dfloor=get_opt(cp["surface"], "dfloor", float, default=1e-14),
        t_merger=t_merger,
        t_post_ms=get_opt(cp["surface"], "t_post_ms", float),
        jobname=jobname,
        n_workers=n_work,
        widths={q: get_opt(cp["surface"], f"d_{q}", float) for q in ejecta.BINS},
        per_iteration_out=get_opt(cp["surface"], "per_iteration_out", bool, default=False),
        rel_tol=rel_tol,
      )
      ejecta.plot(ejecta_out, t_merger)
    except (RuntimeError, OSError) as e:
      print(f"  Skipping ejecta: {e}")
  clock.lap("Ejecta")

  # -------------------------------------------------
  # 10. Neutrino data.
  print("\n-- 7. Neutrinos ----------------------------------------------------")
  neutrino_out = outdir / "surface" / "neutrino"
  neutrino_out.mkdir(parents=True, exist_ok=True)
  try:
    neutrinos.analyze(sph_dirs, neutrino_out, radii=radii, t_merger=t_merger,
                      jobname=jobname, n_workers=n_work, rel_tol=rel_tol)
    neutrinos.plot(neutrino_out, t_merger)
  except (RuntimeError, OSError) as e:
    print(f"  Skipping neutrinos: {e}")
  clock.lap("Neutrinos")

  # -------------------------------------------------
  # 11. Poynting data.
  print("\n-- 8. Poynting ----------------------------------------------------")
  poynting_out = outdir / "surface" / "poynting"
  poynting_out.mkdir(parents=True, exist_ok=True)
  try:
    poynting.analyze(sph_dirs, poynting_out, radii=radii, jobname=jobname,
                     n_workers=n_work, rel_tol=rel_tol)
    poynting.plot(poynting_out, t_merger,
                  stride=get_opt(cp["surface"], "poynting_stride", int, default=1),
                  movie=get_opt(cp["surface"], "movie", bool, default=False))
  except (RuntimeError, OSError) as e:
    print(f"  Skipping Poynting flux: {e}")
  clock.lap("Poynting")

  # -------------------------------------------------
  # 12. Buttefly diagram.
  print("\n-- 9. Butterfly ----------------------------------------------------")
  butterfly_out  = outdir / "surface"/ "butterfly"
  butterfly_out.mkdir(parents=True, exist_ok=True)
  try:
    butterfly.analyze(
      sph_dirs,
      butterfly_out,
      radii=get_opt(cp["butterfly"], "radius", floats, default=(50.0,)),
      jobname=jobname,
      n_workers=n_work,
      rel_tol=rel_tol,
    )
    butterfly.plot(butterfly_out, t_merger)
  except (RuntimeError, OSError) as e:
    print(f". Skipping buttefly diagram: {e}")
  clock.lap("Butterfly")

  # -------------------------------------------------
  # 13. MAD state and neutrino cooling efficiency.
  print("\n-- 10. MAD ---------------------------------------------------------")
  mad_out = outdir / "surface" / "mad"
  mad_out.mkdir(parents=True, exist_ok=True)
  try:
    mad.analyze(
      sph_dirs,
      mad_out,
      radii=get_opt(cp["mad"], "radius", floats, default=(25.0, 50.0, 100.0)),
      jobname=jobname,
      n_workers=n_work,
      rel_tol=rel_tol,
      neutrinos=get_opt(cp["mad"], "neutrinos", bool, default=True),
    )
    mad.plot(
      mad_out,
      horizon,
      t_merger=t_merger,
      t_avg_ms=get_opt(cp["mad"], "t_avg_ms", float, default=5.0),
    )
  except (RuntimeError, OSError) as e:
    print(f"  Skipping MAD analysis: {e}")
  clock.lap("MAD")

  # -------------------------------------------------
  # 14. Post-merger disk.
  print("\n-- 11a. Disk --------------------------------------------------------")
  disk_out = outdir / "volume" / "disk"
  disk_out.mkdir(parents=True, exist_ok=True)
  if not eos_tab:
    print("  Skipping disk analysis: needs 'eos_table' in config.ini!")
  else:
    try:
      disk.analyze(
        str(simpath),
        str(disk_out),
        eos_tab,
        batchtools=batch,
        source=get_opt(cp["disk"], "source", str, default="sph"),
        jobname=jobname,
        drop_first_bins=get_opt(cp["disk"], "drop_first_bins", int),
        tracker=tracker,
        horizon=horizon,
        rho_cut=get_opt(cp["disk"], "rho_cut", float, default=1.0e6),
        rho_keep=get_opt(cp["disk"], "rho_keep", float),
        rho_remnant=get_opt(cp["disk"], "rho_remnant", float, default=1.0e13),
        bound_criterion=get_opt(cp["disk"], "bound_criterion", str, default="bernoulli"),
        r_exclude=get_opt(cp["disk"], "r_exclude", float),
        center=get_opt(cp["disk"], "center", floats),
        r_disk_max=get_opt(cp["disk"], "r_disk_max", float),
        nbins=get_opt(cp["disk"], "nbins", int, default=64),
        rmax=get_opt(cp["disk"], "rmax", float, default=1000.0),
        parker_dir=get_opt(cp["disk"], "parker_dir", str, default="z"),
        parker_eps=get_opt(cp["disk"], "parker_eps", float, default=1.0e-3),
        parker_rmax=get_opt(cp["disk"], "parker_rmax", float),
        parker_smooth=get_opt(cp["disk"], "parker_smooth", int, default=3),
        n_workers=n_work,
        overwrite=get_opt(cp["disk"], "overwrite", bool, default=False),
        print_memory=get_opt(cp["disk"], "print_memory", bool, default=False),
      )
      disk.plot(
        disk_out,
        t_merger=t_merger,
        fps=get_opt(cp["disk"], "movie_fps", int, default=12),
        stride=get_opt(cp["disk"], "movie_stride", int, default=1),
      )
    except (RuntimeError, OSError) as e:
      print(f"  Skipping disk analysis: {e}")
  clock.lap("Disk")

  # -------------------------------------------------
  # 15. Power spectra.
  print("\n-- 11b. Spectra -----------------------------------------------------")
  if not get_opt(cp["disk"], "spectra", bool, default=False):
    print("  Skipping spectra: set 'spectra = true' in [disk] of config.ini to run them.")
  else:
    spectra_out = outdir / "volume" / "spectra"
    spectra_out.mkdir(parents=True, exist_ok=True)
    target_dx = get_opt(cp["spectra"], "target_dx", float)
    if target_dx is None:
      print("  Skipping spectra: set 'target_dx' in [spectra] of config.ini!")
    else:
      try:
        spectra.analyze(
          str(simpath),
          str(spectra_out),
          target_dx,
          win_radius=get_opt(cp["spectra"], "window_radius", float, default=8.0),
          batchtools=batch,
          jobname=jobname,
          drop_first_bins=get_opt(cp["spectra"], "drop_first_bins", int),
          tracker=tracker,
          center=get_opt(cp["spectra"], "center", floats),
          n_workers=get_opt(cp["spectra"], "n_workers", int, default=n_work),
          overwrite=get_opt(cp["spectra"], "overwrite", bool, default=False),
        )
        spectra.plot(
          spectra_out,
          fps=get_opt(cp["spectra"], "movie_fps", int, default=12),
          stride=get_opt(cp["spectra"], "movie_stride", int, default=1),
        )
      except (RuntimeError, OSError) as e:
        print(f"  Skipping spectra: {e}")
    clock.lap("Spectra")

  clock.summary()
  