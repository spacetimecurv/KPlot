"""
Overlay neutrino diagnostics from two (or more) simulations on the same axes.

Reuses the .txt outputs already produced by kplot.sphere.neutrinos in each
model's analysis directory (no data regeneration).  Both models are drawn on
one figure:

  * each quantity (neutrino species / total) keeps the SAME color across models;
  * the models are distinguished by line style (1st = solid, 2nd = dashed, ...);
  * time is measured relative to each model's own merger (single merger marker
    at t - t_merger = 0);
  * the x-range is clipped to the overlap of the models (i.e. the shorter window);
  * a model legend (line style) is placed at the lower right.

Example
-------
kplot-sphere-compare \
    --dir /lus/.../bundle_run/LR/analysis             --label "eq (corr on)" \
    --dir /lus/.../bundle_run/VVLR_eq_number/analysis --label "non-eq" \
    --out fig_neutrino_comparison.pdf
"""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
import argparse
import os

# Third-party libraries.
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# KPlot utility.
from kplot.utils.constants import MSUN_TO_MS
from kplot.utils.style import _style, _DIM, _CYAN


# =============================================================
# Labeks and setup.
# =============================================================
SPECIES   = ['nue', 'nua', 'nux', 'anux']
SP_LABEL  = [r'$\nu_e$', r'$\bar\nu_e$', r'$\nu_x$', r'$\bar\nu_x$']
SP_COLOR  = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
LINESTYLES = ['-', '--', ':', '-.']


# =============================================================
# Comparison helpers.
# =============================================================
def read_merger_time(analysis_dir: str, fname: str = "merger_time.txt") -> float | None:
  """
  Parse t_merger [M_sun] from <analysis_dir>/<fname> (first numeric line).

  Parameters:
  analysis_dir (str): Directory holding the file.
  fname (str): File name.

  Returns:
  The merger time [M_sun], or None if the run has no merger.
  """
  with open(os.path.join(analysis_dir, fname)) as fh:
    for line in fh:
      s = line.strip()
      if s and not s.startswith("#"):
        return float(s.split()[0])
  return None


def load_model(analysis_dir: str, t_merger: float) -> dict:
  """
  Load the luminosity and mean-energy series of one model.

  Parameters:
  analysis_dir (str): Neutrino analysis directory of the model.
  t_merger (float): Merger time [M_sun].

  Returns:
  {'Lnu', 'Ltot', 'Eav', 't_merger'}, with times t - t_merger [ms].
  """
  def load(fname: str) -> np.ndarray:
    """
    Load one series and shift its time to t - t_merger [ms].

    Parameters:
    fname (str): File name inside analysis_dir.

    Returns:
    The data with the shifted time column.
    """
    d = np.loadtxt(os.path.join(analysis_dir, fname))
    d[:, 0] = (d[:, 0] - t_merger) * MSUN_TO_MS     # -> t - t_merger [ms]
    return d

  return {
      'Lnu':  {sp: load(f'Lnu_E_{sp}.txt') for sp in SPECIES},
      'Ltot': load('Lnu_E_total.txt'),
      'Eav':  {sp: load(f'Eav_{sp}.txt') for sp in SPECIES},
      't_merger': t_merger,
  }


def overlap_xlim(models: list[dict]) -> tuple[float, float]:
  """
  Time range [ms] covered by all models.

  Parameters:
  models (list[dict]): Models from load_model.

  Returns:
  (left, right) of the common window.
  """
  lefts, rights = [], []
  for m in models:
    t = m['Ltot'][:, 0]
    lefts.append(t.min())
    rights.append(t.max())
  return max(lefts), min(rights)


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """
  Command-line entry point of the neutrino model comparison.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  None.
  """
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--dir", action="append", required=True, dest="dirs",
                      help="Analysis directory of a model (repeat for each). "
                           "First is solid, second dashed, etc.")
  parser.add_argument("--label", action="append", dest="labels",
                      help="Legend label for each --dir (repeat, same order).")
  parser.add_argument("--t-merger", action="append", type=float, dest="t_mergers",
                      help="Override merger time [M_sun] per model (else read "
                           "from each model's merger_time.txt).")
  parser.add_argument("--out", default="fig_neutrino_comparison.pdf",
                      help="Output figure filename (written into --outdir).")
  parser.add_argument("--outdir", default=None,
                      help="Where to write the figure "
                           "(default: <first --dir>/comparison_plot/).")
  parser.add_argument("--xlim-ms", nargs=2, type=float, default=None,
                      metavar=("LO", "HI"),
                      help="Override x-range [ms] (default: model overlap).")
  args = parser.parse_args(argv)

  dirs = args.dirs
  labels = args.labels or [os.path.basename(os.path.normpath(os.path.dirname(d) or d))
                           for d in dirs]
  if len(labels) != len(dirs):
    parser.error("Number of --label must match number of --dir.")
  t_mergers = args.t_mergers if args.t_mergers else [None] * len(dirs)
  if len(t_mergers) != len(dirs):
    parser.error("Number of --t-merger must match number of --dir.")
  if len(dirs) > len(LINESTYLES):
    parser.error(f"At most {len(LINESTYLES)} models supported.")

  t_mergers = [read_merger_time(d) if tm is None else tm for d, tm in zip(dirs, t_mergers)]
  no_merger = [d for d, tm in zip(dirs, t_mergers) if tm is None]
  if no_merger:
    print(f"  {_style('$', _DIM)} Skipping comparison: no merger in {_style(', '.join(no_merger), _CYAN)}!")
    return

  models = [load_model(d, tm) for d, tm in zip(dirs, t_mergers)]
  styles = LINESTYLES[:len(models)]

  if args.xlim_ms is not None:
    xlo, xhi = args.xlim_ms
  else:
    xlo, xhi = overlap_xlim(models)

  fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
  fig.suptitle("BNS - Neutrino emission: model comparison", fontsize=13)

  # ---- Panel 0: energy luminosity (log) ----
  ax = axes[0]
  for m, ls in zip(models, styles):
    ax.semilogy(m['Ltot'][:, 0], m['Ltot'][:, 1], color='black', lw=1.5, ls=ls)
    for sp, col in zip(SPECIES, SP_COLOR):
      d = m['Lnu'][sp]
      ax.semilogy(d[:, 0], d[:, 1], color=col, lw=1.0, ls=ls)
  ax.axvline(0.0, color='gray', ls=':', lw=0.9)
  ax.set_xlabel(r'$t - t_\mathrm{merger}$ [ms]')
  ax.set_ylabel(r'$L_{\nu,E}$  [erg s$^{-1}$]')
  ax.set_ylim(1e51, 3e54)
  ax.set_xlim(xlo, xhi)
  ax.set_title('Energy luminosity')

  # ---- Panel 1: mean neutrino energy (linear) ----
  ax = axes[1]
  for m, ls in zip(models, styles):
    for sp, col in zip(SPECIES, SP_COLOR):
      d = m['Eav'][sp]
      ax.plot(d[:, 0], d[:, 1], color=col, lw=1.2, ls=ls)
  ax.axvline(0.0, color='gray', ls=':', lw=0.9)
  ax.set_xlabel(r'$t - t_\mathrm{merger}$ [ms]')
  ax.set_ylabel(r'$\langle\varepsilon_\nu\rangle$  [MeV]')
  ax.set_ylim(0, 60)
  ax.set_xlim(xlo, xhi)
  ax.set_title('Mean neutrino energy')

  # ---- Legends ----
  # Quantity (color) legend on the luminosity panel.
  qhandles = [Line2D([0], [0], color='black', lw=1.5, label='total')]
  qhandles += [Line2D([0], [0], color=c, lw=1.2, label=l)
               for c, l in zip(SP_COLOR, SP_LABEL)]
  leg_q = axes[0].legend(handles=qhandles, fontsize=9, ncol=2, loc='upper right')
  axes[0].add_artist(leg_q)

  # Model (line-style) legend at the lower right of each panel.
  mhandles = [Line2D([0], [0], color='dimgray', lw=1.5, ls=ls, label=lab)
              for ls, lab in zip(styles, labels)]
  for ax in axes:
    ax.legend(handles=mhandles, fontsize=9, loc='lower right',
              framealpha=0.9, title=None)

  fig.tight_layout()
  outdir = args.outdir or os.path.join(dirs[0], 'comparison_plot')
  os.makedirs(outdir, exist_ok=True)
  out = os.path.join(outdir, args.out)
  fig.savefig(out, dpi=150, bbox_inches='tight')
  print(f"  {_style('$', _DIM)} Saved {_style(out, _CYAN)}")
  print(f"  {_style('$', _DIM)} models: " + ", ".join(f"{l} (t_merger={m['t_merger']:g} M_sun, ls='{s}')"
                                   for l, m, s in zip(labels, models, styles)))
  print(f"  {_style('$', _DIM)} x-range: [{xlo:.2f}, {xhi:.2f}] ms about merger")


if __name__ == "__main__":
  main()
