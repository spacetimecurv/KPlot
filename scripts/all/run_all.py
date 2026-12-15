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
from kplot.system.waveforms import Waveform
from kplot.utils.cli import get_opt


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

  t_merger = None
  if wave.psi4_data is not None:
    wave.merger_time()
    t_merger = ret_time(wave.t_merger, wave_radius, wave_madm)

  wave.plot_strain(wave_out)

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
  