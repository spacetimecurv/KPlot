"""Code-unit (G = c = M_sun = 1) conversions, derived from `kplot.system.units`."""

# =============================================================
# Modules.
# =============================================================
# Third-party libraries.
import numpy as np

# KPlot utility.
from kplot.system.units import CGS, GEOMETRIC_SOLAR


# =============================================================
# Constants.
# =============================================================
CLIGHT_CGS = CGS.c
MSUN_CGS   = CGS.Msun
MEV        = CGS.MeV
LENGTH_CM  = 1.0 / GEOMETRIC_SOLAR.length  # 1 code length in cm
MSUN_TO_S  = 1.0 / GEOMETRIC_SOLAR.time
MSUN_TO_MS = MSUN_TO_S * 1e3

# Some units for disk.py.
L_UNIT   = LENGTH_CM                            # cm  (1 code length)
T_UNIT   = MSUN_TO_S                            # s   (1 code time)
RHO_UNIT = MSUN_CGS / L_UNIT**3                 # g/cm^3
P_UNIT   = RHO_UNIT * CLIGHT_CGS**2             # erg/cm^3
B_UNIT   = np.sqrt(4.0 * np.pi * P_UNIT)        # Gauss
J_UNIT   = MSUN_CGS * L_UNIT * CLIGHT_CGS       # g cm^2 / s
JSPEC_UNIT = L_UNIT * CLIGHT_CGS
KM       = 1.0e5

# Code power (M_sun c^2 per code time) in erg/s, i.e. c^5/G.
CODE_POWER_CGS = CGS.c**5 / CGS.G
