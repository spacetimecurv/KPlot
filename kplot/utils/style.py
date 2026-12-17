"""Some printing style utilities."""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
import sys
import os


# =============================================================
# Style helpers.
# =============================================================
# ANSI styles used to decorate terminal reports.
_BOLD = '1'
_DIM = '2'
_CYAN = '36'

def _style(text, *codes):
  """Wrap text in ANSI escape codes, unless the output does not support them."""
  if not sys.stdout.isatty() or os.environ.get('NO_COLOR'):
    return text
  return f'\033[{";".join(codes)}m{text}\033[0m'
