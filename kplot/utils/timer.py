"""Wall-clock timing of pipeline steps."""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
import time

# KPlot utility.
from kplot.utils.style import _style, _BOLD, _CYAN


# =============================================================
# Helpers.
# =============================================================
def _fmt(sec: float) -> str:
  """Duration as '1h 02m 03.4s', '2m 03.4s' or '3.4s'."""
  m, s = divmod(sec, 60.0)
  h, m = divmod(int(m), 60)
  if h:
    return f"{h}h {m:02d}m {s:04.1f}s"
  if m:
    return f"{m}m {s:04.1f}s"
  return f"{s:.1f}s"


# =============================================================
# Timer class.
# =============================================================
class Timer:
  """
  Reports the time since previous lap and total time since timer was created.
  """
  def __init__(self) -> None:
    self.start = self.last = time.perf_counter()
    self.laps  = {}


  def lap(self, name: str) -> none:
    now = time.perf_counter()
    self.laps[name] = now - self.last
    self.last = now
    print(f"{name} took {_style(_fmt(self.laps[name]), _BOLD)}")


  def summary(self) -> None:
    print("\n-- Timing --------------------------------------------------------")
    for name, dt in self.laps.items():
      print(f"  {name:<12} {_fmt(dt):>14}")
    print(f"  {'Total':<12} {_style(_fmt(time.perf_counter() -self.start), _BOLD):>14}")