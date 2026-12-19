# KPlot
Interfacing plot-tools to create some plotting utilities for commonly used AthenaK output.

## Credits
The spherical-surface analysis in ```kplot.sphere``` and ```scripts/sphere/```
(ejecta, neutrino and merger-time diagnostics) is taken from
[AthenaK_BNS_visualization](https://github.com/yiqiu0714/AthenaK_BNS_visualization). The full-run plotter ```kplot.system``` is likewise adapted from that repository's ```BNS_all.py```.
```kplot``` also builds on [plot-tools](https://github.com/jfields7/plot-tools)
(```athplot```), which is installed as a dependency.

## Build
Clone the repository to the local workstation with:
```bash
git clone https://github.com/spacetimecurv/KPlot.git
```
Build KPlot and plot-tools with:
```bash
pip install -e .
```
The packages are now built and can be used elsewhere. It is recommended to do this in a separate
environment to keep it from the global PATH.

## Usage
Currently supported are the following classes:
- ```HorizonFinder``` (reads in data from the AthenaK horizon finder, and rebuilds the horizon
  surface ```r(theta, phi)``` from the ```horizon_shape``` files)
- ```BatchMerger``` (concatenates batchtools ```output-*``` files)
- ```Waveform``` (reads in waveform data, computes merger time, strain and kick)
- ```History``` (reads in ```.hst``` files)
- ```Units``` (creates a unit conversion system for derived variables)
- ```SystemPlotter``` (full-run simulation visualizer spanning all ```output-XXXX``` restart segments)
- ```kplot.sphere``` (ejecta, neutrino, MAD and Penrose analysis of spherical-surface extraction output)
- ```kplot.volume``` (post-merger disk diagnostics from 3D volume-domain snapshots)

Some examples outline the usage. Once built, the utilities can be called with, e.g.:
```python
from kplot.system.plotter import SystemPlotter
from kplot.system.horizon import HorizonFinder
```

Each workflow has a shell driver (and there are also selected examples for usage):

| Workflow | Example | Driver |
|---|---|---|
| Full-run visualization | [```examples/plot_system.py```](examples/plot_system.py) | [```scripts/system/plot_system.sh```](scripts/system/plot_system.sh) |
| Ejecta + neutrino analysis | [```examples/analyze_sphere.py```](examples/analyze_sphere.py) | [```scripts/sphere/run_analysis.sh```](scripts/sphere/run_analysis.sh) |
| Penrose process analysis | *(none yet)* | [```scripts/sphere/run_penrose.sh```](scripts/sphere/run_penrose.sh) |
| Post-merger disk analysis | *(none yet)* | [```scripts/volume/run_analysis.sh```](scripts/volume/run_analysis.sh) |

### Repository layout
The package is split into three subpackages, each with a matching driver folder in
```scripts/```, plus a shared ```utils/``` package:

```
kplot/              the installed Python package
  system/           whole-run diagnostics
                      plotter.py (SystemPlotter), history.py, horizon.py,
                      waveforms.py, batchutils.py, tracker.py,
                      units.py, checkpoints.py, rhine.py,
                      meshblocks.py, parfile.py
  sphere/           spherical-surface (sph) extraction analysis
                      ejecta.py, neutrinos.py, poynting.py,
                      butterfly.py, mad.py, penrose.py
  volume/           3D volume-domain (bin or sph volume) analysis
                      cells.py, disk.py, spectra.py, slice3D.py
  utils/            helpers shared by all of the above (see below)
scripts/            ready-to-edit shell drivers, one folder per workflow
  common.sh         config.ini parser shared by the drivers
  system/           plot_system.sh                                  -> kplot.system
  sphere/           run_analysis.sh, run_butterfly.sh, run_mad.sh,
                    run_penrose.sh, config.ini                      -> kplot.sphere
  volume/           run_analysis.sh, config.ini                     -> kplot.volume
examples/           small, self-contained usage examples
```

```kplot.system``` covers the simulation as a whole (history files, trackers,
horizons, waveforms, slice series); ```kplot.sphere``` covers what crosses a
spherical extraction surface (ejecta, neutrinos); ```kplot.volume``` covers the
3D volume domain (currently the post-merger disk). By default all three expect the data in a
batchtools-like arrangement, i.e. in folders with the signature ```output-XXXX``` under
```simpath```. If the data lives in a single directory instead, set ```batchtools = false``` in
the driver's ```config.ini``` (or pass ```--no-batchtools``` on the command line).

Dumps are found by the **fields** they hold, not by their output block names
(```kplot.utils.catalog```). The lapse may come from a ```z4c_alpha``` or a ```z4c_gauge```
block, the M1 moments from ```rad_m1_E/N/F``` or ```rad_m1_moments```, and blocks written at
different cadences or started at a restart are matched by their cycle.

### Shared helpers (```kplot.utils```)
Code used by more than one analysis lives in ```kplot.utils```, so each analysis
script only holds its own physics:
- ```surface.py``` - the common driver for all sph analyses: finds the dumps, builds one
  ```Surface``` per snapshot and radius, and runs a ```compute(surface, ctx)``` function
  in parallel. A new sph analysis only needs to write that one function.
- ```catalog.py``` - field-based lookup of bin and sph dumps across segments
- ```sph.py``` - reader for the sph VTK dumps (single or multi-radius files)
- ```bin3d.py``` - 3D binary dumps: reader, meshblock geometry, tracker position lookup
- ```grmhd.py``` - 3+1 GRMHD operations (four-velocity, magnetic four-vector, metric determinant, ...)
- ```eos.py``` - PyCompOSE HDF5 EOS tables
- ```quadrature.py``` - surface integration weights
- ```parallel.py``` - the process pool used for the per-snapshot loops
- ```cli.py```, ```plotting.py```, ```movie.py```, ```constants.py``` - shared command-line options,
  plotting helpers and unit conversions

### Full-run simulation visualization
```SystemPlotter``` combines every batchtools ```output-XXXX``` restart segment (see note above) of an AthenaK run and renders 1-D history/time-series plots plus parallel 2-D slice frames
(density, temperature, Y_e, radiation-M1 fields, neutrino energies, and surface stability criteria (Schwarzschild/Ledoux)) with optional
compact-object tracker, black-hole apparent-horizon and AMR-grid overlays.
Physical quantities are converted through ```kplot.system.units```
(```code```/```cgs```/```ngs```). The slice plane is selectable
(```plane```: ```xy```, ```xz```, ```yz```)
and the time axis/title units can be ```Msun``` (default) or ```ms```
(```time_units```). Each frame series is written to its own
```<figpath>/<diagnostic>_<plane>/``` subfolder (e.g. ```Figs/temperature_xy/```),
and ```utils/movie.py``` builds one movie per folder into
```<figpath>/all_movies/```.

For runs that cover large distances (e.g. scattering), ```zoom_domain``` (```--zoom-domain```,
in code units relative to the tracker, e.g. ```(-20,20)```) switches to a zoom layout:
a square overview panel (```domain```) with one zoomed-in panel per compact object above it,
each following its object through the tracker. These frames go to ```<diagnostic>_<plane>_zoom/```.
```show_marker = false``` (```--no-tracker-marker```) hides the tracker cross and keeps the
(faded) path drawn by ```show_path```.

It can be driven by the following python command:
```python
from kplot.system.plotter import SystemPlotter
SystemPlotter(simpath="/path/to/sim", units="cgs", jobname="bhns",
              plane="xy", show_horizon=True).run(["density", "history"])
```
or from the command line:
```bash
python3 -m kplot.system --simpath /path/to/sim --units cgs \
    --jobname bhns --plane xy --show-horizon --sections density history
# or, via the installed console script:
kplot-system --simpath /path/to/sim --units cgs --sections density history
```

A automated script lives in
[```scripts/system/```](scripts/system/). Configuration goes through ```scripts/system/config.example.ini```:
```bash
cd scripts/system
cp config.example.ini config.ini    # set parameters
bash plot_system.sh
```
Make sure to modify the ```config.ini``` file, before running the bash script, since
otherwise default values will be applied.

### Spherical-surface analysis (ejecta + neutrinos)
```kplot.sphere``` analyses AthenaK's spherical-surface extraction output
(```file_type = sph```) - what crosses the extraction sphere, spanning all
batchtools ```output-XXXX``` restart segments:
- ```kplot.system.waveforms``` - merger time from max ```|psi4_22|^2``` of the GW (2,2) mode;
  without a merger ```run_analysis.sh``` skips the ejecta step
- ```kplot.sphere.ejecta``` - ejecta mass flux, ```v_inf```/```theta```/```Y_e``` distributions
  (geodesic and Bernoulli criteria; needs a PyCompOSE HDF5 EOS table)
- ```kplot.sphere.neutrinos``` - M1 neutrino luminosities and flux-weighted mean
  energies per species (```rad_m1_E/F/N``` output)
- ```kplot.sphere.poynting``` - sphere-integrated Poynting luminosity and its
  angular map vs time

Ejecta, neutrino and Poynting results are each written to one HDF5 file
(```ejecta.h5```, ```neutrinos.h5```, ```poynting.h5```) with one group ```r<radius>```
per requested radius; the module docstrings show how to read them.
- ```kplot.sphere.butterfly``` - density-weighted, azimuthally-averaged toroidal
  field vs theta and time (dynamo polarity reversals, cf. arXiv:2211.07158) and its
  figure ```fig_butterfly```; runs independently of the other steps on its own
  (typically inner-disk) radius and needs no merger time
- ```kplot.sphere.mad``` - SANE/MAD state and neutrino cooling efficiency: accretion
  rate and magnetic flux on black-hole centred spheres, the dimensionless flux
  $\phi = \Phi_B / \sqrt{\dot{M} r_g^2}$ (Gaussian units, MAD at $\phi \sim 50$) and
  $\eta = L_\nu / (\dot{M} c^2)$ (figures ```fig_mad```, ```fig_eta_mdot```)
- ```kplot.sphere.penrose``` - generalized Penrose process after
  [Lasota et al. 2014](https://arxiv.org/abs/1310.7499): energy and angular-momentum fluxes
  through spheres close to the horizon, their EM and matter parts, theta profiles,
  the field-line angular velocity $\Omega_F / \omega_H$, and the Noether current
  $P^\mu = -T^\mu_{\ t}$; optionally also $P^2$ on x-z slices through the black hole
  from the 3D dumps
Also here a pipeline exists under [```scripts/sphere/```](scripts/sphere/):
```bash
cd scripts/sphere
cp config.example.ini config.ini    # set parameteres
bash run_analysis.sh                # merger time + ejecta + neutrino + plots
bash run_analysis.sh --ejecta       # or run individual steps
bash run_butterfly.sh               # butterfly diagram at butterfly_radius (own output dir)
bash run_butterfly.sh --plot        # re-plot without re-running the analysis
bash run_mad.sh                     # SANE/MAD flux + cooling efficiency (own output dir)
bash run_mad.sh --plot              # re-plot, e.g. with another mad_t_avg
bash run_penrose.sh                 # Penrose analysis + plots + x-z slices (own output dir)
bash run_penrose.sh --plot          # re-plot only
bash run_penrose.sh --slices        # only redo the x-z slices (+ the quick re-plot)
```
The butterfly diagram is written to ```<simpath>/butterfly_<R>M/```. Its time axis is
```t - t_merger``` if ```butterfly_t_merger``` is set in ```config.ini```, and the absolute
time otherwise.

The MAD diagnostics are written to ```<simpath>/mad/```. They take $L_\nu$ and the
merger time from the ```run_analysis.sh``` output directory, so run that first for
$\eta$, and $M_\mathrm{BH}$ from the merged horizon summary (see the ```[mad]``` section of
```config.ini```).

The Penrose outputs are written to ```<simpath>/penrose/```. The analysis needs
```mhd_w_bcc```, ```adm``` and ```z4c``` sph output on spheres centred on the black hole
(radii in ```penrose_radii```), the EOS table, and the horizon summary for $M_\mathrm{BH}$ and
$\omega_H$. The slices also read the 3D dumps, the black-hole tracker and the horizon shape
files. By default every 3D snapshot is plotted; set ```penrose_slice_snapshots``` to pick a few
(see the ```[penrose]``` section of ```config.ini```).

Each step is also an installed console script, so it can be run directly:
```bash
# merger time (writes merger_time.txt, read back by the other steps)
kplot-waveform-mergertime --simpath /path/to/sim --radius 300 \
    --out /path/to/sim/analysis/merger_time.txt

# ejecta: pass --sph-dir once per restart segment
kplot-sphere-ejecta --sph-dir /path/to/sim/output-0000/sph \
                    --sph-dir /path/to/sim/output-0001/sph \
    --eos-table DD2.h5 --output-dir /path/to/sim/analysis \
    --radius 300 --jobname bns --t-merger 3122.5 --t-post-ms 25

# neutrinos (needs rad_m1_moments sph output at the same radius)
kplot-sphere-neutrinos --sph-dir /path/to/sim/output-0000/sph \
    --output-dir /path/to/sim/analysis --radius 300 --t-merger 3122.5

# Poynting flux (luminosity + hemisphere movie)
kplot-sphere-poynting --sph-dir /path/to/sim/output-0000/sph \
    --output-dir /path/to/sim/analysis --radius 300 --t-merger 3122.5

# butterfly diagram (analysis + figure); --t-merger is optional
kplot-sphere-butterfly --sph-dir /path/to/sim/output-0000/sph \
    --output-dir /path/to/sim/butterfly_50M --radius 50 --plot
```
or driven as a library - see [```examples/analyze_sphere.py```](examples/analyze_sphere.py):
```python
import glob
from kplot.sphere import ejecta, neutrinos
from kplot.system.waveforms import Waveform

simpath, radius = "/path/to/sim", 300.0
sph_dirs = sorted(glob.glob(f"{simpath}/output-*/sph"))

# merger time from the peak of |psi4_22|^2 of the GW (2,2) mode
wave = Waveform(simpath, radius)
wave.merger_time()

# ejecta: only the first 25 ms after merger enter the histograms
out = f"{simpath}/analysis"
if wave.t_merger is not None:
  ejecta.analyze(sph_dirs, "DD2.h5", out, radius=radius, jobname="bns",
                 t_merger=wave.t_merger, t_post_ms=25.0, n_workers=8)
  ejecta.plot(out, radius, wave.t_merger)

neutrinos.analyze(sph_dirs, out, radius=radius, t_merger=wave.t_merger, n_workers=8)
neutrinos.plot(out, radius, wave.t_merger)
```

Each module writes its outputs (plain text and HDF5) and its own figures to
```<simpath>/analysis/```, so the figures can be redrawn with ```plot()``` later
without re-reading the VTK files.

### Post-merger disk analysis (volume)
```kplot.volume``` analyses the volume around the remnant, either from AthenaK's 3D
output (```file_type = bin```) or from an sph volume (```file_type = sph``` with many radii,
```center_tracker = 0```). ```kplot.volume.cells``` reads either into flat arrays of cells,
so the analyses do not depend on the grid:
- ```kplot.volume.disk``` - per-snapshot post-merger disk diagnostics (mass,
  angular momentum, MRI quality factor, ...) from the primitives, ADM metric, lapse and
  shift (```--source bin``` or ```--source sph```), an EOS table and a tracker/horizon file
  (or a manual center; for an sph volume its center by default). On an sph volume the
  native grid spacing is unknown, so the quality factors and dz diagnostics are NaN.
  Its plot step (```--plot```/```--plot-only```) draws the scalars and the Parker
  spacetime diagram and renders movies of the histograms, the j-rho histograms and the
  profiles

The driver lives in [```scripts/volume/```](scripts/volume/):
```bash
cd scripts/volume
cp config.example.ini config.ini    # set simpath (+ batchtools) + eos_table for your machine
bash run_analysis.sh                # disk analysis + spectra + plots + movies
bash run_analysis.sh --disk         # or run individual steps
bash run_analysis.sh --plot         # re-plot without re-running the analysis
```
Results are written to ```<simpath>/disk/```:
```
disk.h5                     one group per snapshot: scalars/, histograms/ (incl. jrho/),
                            profiles/{cylindrical,parker}/
disk_scalars.png            disk mass, Ye, T, R, B, Q_tot, 1/beta over time
disk_parker_spacetime.png   Parker/Newcomb criteria and 1/beta over r and t
disk_histograms.mp4         Ye/entropy/temperature/dz histograms
disk_jrho.mp4               j-rho histograms
disk_profiles.mp4           radial profiles (Sigma, rho, Ye, T, H/R, Omega) and the
                            Parker/Newcomb unstable fractions
spectra.h5                  one group per snapshot: k, P_v, P_B, P_KE (3D bin dumps only)
spectra.mp4                 power spectra with Kolmogorov/Kazantsev reference slopes
```
