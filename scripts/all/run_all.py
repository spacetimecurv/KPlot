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
from collections import defaultdict

# Third-party libraries.
from watpy.wave.gwutils import ret_time

# KPlot utility.
from kplot.sphere.mergertime import merger_time 
from kplot.system.history import History
from kplot.system.horizon import HorizonFinder
from kplot.system.plotter import SystemPlotter
from kplot.system.tracker import Tracker
from kplot.system.waveforms import Waveform
from kplot.utils.cli import get_opt
from kplot.utils.movie import make_movies


if __name__ == '__main__':
  # -------------------------------------------------
  # 1. Set up the ConfigParser.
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
               "plotter-sections", "ejecta"):
    if not cp.has_section(name):
      cp.add_section(name) # uses the defaults
  
  # -------------------------------------------------
  # 2. Read the base parameters.
  simpath = Path(cp["paths"].get("simpath"))
  batch   = cp["paths"].getboolean("batchtools")
  jobname = cp["paths"].get("jobname")

  # -------------------------------------------------
  # 3. Create output directory.
  outdir = simpath / "diagnostics"
  outdir.mkdir(parents=True, exist_ok=True)

  # -------------------------------------------------
  # 4. Waveform data.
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

  # -------------------------------------------------
  # 5. Horizon data.
  horizon_out   = outdir / "horizon"
  horizon_out.mkdir(parents=True, exist_ok=True)
  horizon_index = get_opt(cp["horizon"], "index", int, default=0)
  horizon_mbh   = get_opt(cp["horizon"], "mbh", float)
  horizon_chibh = get_opt(cp["horizon"], "chibh", float)
  horizon = HorizonFinder(simpath, jobname, horizon_index, batch)
  horizon.plot_horizon(horizon_out, t_merger, horizon_mbh, horizon_chibh) 

  # -------------------------------------------------
  # 6. History data.
  history_out = outdir / "history"
  history_out.mkdir(parents=True, exist_ok=True)
  history_kind = get_opt(cp["history"], "kind", lambda v: [x.strip() for x in v.split(",")], default=[])
  for k in history_kind:
    history = History(simpath, jobname, k, batch)
    history.plot_history(history_out, t_merger)
  
  # -------------------------------------------------
  # 7. Tracker data and eccentricity.
  tracker_out = outdir / "tracker"
  tracker_out.mkdir(parents=True, exist_ok=True)
  tracker = Tracker(simpath, jobname, batch)
  tracker.plot_tracker(tracker_out)

  # Eccentricity.
  tracker.calc_eccentricity(
    output_path=tracker_out,
    d_range=get_opt(cp["tracker"], "d_range", floats, default=(0.95, 0.7))
  )

  # -------------------------------------------------
  # 8. 2D slices.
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
  