"""Read waveform data and compute kick velocity."""

from pathlib import Path

from kplot.system.waveforms import Waveform

path = Path('/home/no96soq/athenak/runs/PhysicsComparisonBHNS/Res_MHD_M1')
waveform = Waveform(path, 400.0, 6.373609, 0.007871519412915)

waveform.merger_time()
waveform.plot_strain(path)
waveform.compute_kick(path)
