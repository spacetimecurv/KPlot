"""List the checkpoints of a simulation or compute quantities from them."""

# =============================================================
# Modules.
# =============================================================
# Import necessary standard libaries.
import argparse
import os
import struct
import sys
import time as _time
from multiprocessing import Pool
from pathlib import Path

# Third-party libraries.
import numpy as np

# KPlot utility.
from kplot.utils.bin3d import par, parse_par_dump
from kplot.utils.catalog import find_segments


# =============================================================
# Defaults (CHANGE if .rst changes).
# =============================================================
# Keep these numbers consistent with .rst structure.
SIZEOF_REGIONSIZE = 9 * 8
SIZEOF_REGIONINDCS = 19 * 4
SIZEOF_RNG_STATE = 296
NZ4C = 22
NADM = 17


# =============================================================
# Find checkpoints and list them.
# =============================================================
def _nfluid(pars: dict, block: str) -> int | None:
  """Number of conserved variables of <hydro>/<mhd>, or None without the block."""
  if block not in pars:
    return None
  nbase = 4 if par(pars, block, "eos", str) == "isothermal" else 5
  return nbase + par(pars, block, "nscalars", int, 0)


def record_checkpoint_sections(pars: dict, n, ds: int | None) -> dict:
  """
  Byte offsets and shapes of the arrays in one MeshBlock record.

  Parameters:
  pars (dict): Parameter dump of the restart file from parse_par_dump().
  n: Cells per MeshBlock including ghost zones (n1, n2, n3).
  ds (int): Record size in bytes, or None if unknown.

  Returns:
  dict name -> (offset, shape) of every section with a known position.
  """
  n1, n2, n3 = (int(x) for x in n)
  cell = (n3, n2, n1)
  secs = []
  for blk in ("hydro", "mhd"):
    nv = _nfluid(pars, blk)
    if nv is not None:
      secs.append((blk, (nv, *cell)))
  if any(s[0] == "mhd" for s in secs):
    i = [s[0] for s in secs].index("mhd") + 1
    secs[i:i] = [("b1", (n3, n2, n1 + 1)), ("b2", (n3, n2 + 1, n1)),
                 ("b3", (n3 + 1, n2, n1))]
  if "radiation" in pars:
    secs.append(("rad", (None, *cell)))
  if "radiation_m1" in pars:
    secs.append(("radm1", (None, *cell)))
  if "turb_driving" in pars:
    secs.append(("force", (3, *cell)))
  if "z4c" in pars:
    secs.append(("z4c", (NZ4C, *cell)))
  elif "adm" in pars:
    secs.append(("adm", (NADM, *cell)))

  unknown = [i for i, (_, shape) in enumerate(secs) if shape[0] is None]
  if len(unknown) == 1 and ds is not None:
    known = sum(8 * int(np.prod(s)) for _, s in secs if s[0] is not None)
    nv, rem = divmod(ds - known, 8 * n1 * n2 * n3)
    if nv <= 0 or rem:
      return {}
    i = unknown[0]
    secs[i] = (secs[i][0], (nv, *cell))

  out, off = {}, 0
  for name, shape in secs:
    if shape[0] is None:
      return out
    out[name] = (off, shape)
    off += 8 * int(np.prod(shape))
  if ds is not None and off != ds:
    return {}
  return out


def read_checkpoint_layout(rst_path: str) -> dict:
  """
  Read the layout of the .rst file and return dict with important
  informations.

  Parameters:
  rst_path (str): Path to the .rst checkpoint file.

  Returns:
  dict of the checkpoint parameters.
  """
  fsize = os.path.getsize(rst_path)
  # Scan in chunks until '<par_end>'.
  chunk, max_head = 1 << 20, 64 << 20
  with open(rst_path, "rb") as f:
    head = b""
    while True:
      loc = head.find(b"<par_end>")
      eol = head.find(b"\n", loc) if loc >= 0 else -1
      if eol >= 0:
        break
      data = f.read(chunk)
      if not data or len(head) >= max_head:
        raise ValueError("No '<par_end>' marker found!")
      head += data
    pars = parse_par_dump(head[:eol + 1].decode(errors='replace').splitlines())
    f.seek(eol + 1)
    nmb, root = struct.unpack('<ii', f.read(8))
    msize = np.frombuffer(f.read(SIZEOF_REGIONSIZE), '<f8')
    mind = np.frombuffer(f.read(SIZEOF_REGIONINDCS), '<i4')
    bind = np.frombuffer(f.read(SIZEOF_REGIONINDCS), '<i4')
    t, dt, ncycle = struct.unpack('<ddi', f.read(20))
    lloc = np.frombuffer(f.read(16 * nmb), '<i4').reshape(nmb, 4)
    f.read(4 * nmb)                                   # cost
    pos = f.tell()
    has_z4c = "z4c" in pars
    rng = SIZEOF_RNG_STATE if "turb_driving" in pars else 0
    # detect number of trackers: header + nmb*data_size must equal file size
    found = None
    for nco in (range(0, 33) if has_z4c else [None]):
      off = pos + ((8 + 24 * nco) if has_z4c else 0) + rng
      f.seek(off)
      ds, = struct.unpack('<Q', f.read(8))
      if ds > 0 and off + 8 + nmb * ds == fsize:
        found = (off + 8, ds)
        break

  data_start, ds = found if found is not None else (None, None)
  ng = int(bind[0])
  nx = bind[1:4].astype(int)
  n = np.where(nx > 1, nx + 2 * ng, 1)   # n1, n2, n3
  nrb = mind[1:4] // nx
  length = msize[3:6] - msize[0:3]
  lev = lloc[:, 3] - root
  dx = np.stack([(length[d] / nrb[d] / nx[d]) / 2.0 ** lev for d in range(3)], axis=1)
  w = (length / nrb)[None, :] / 2.0 ** lev[:, None]
  xmin = msize[None, 0:3] + lloc[:, :3] * w
  return dict(time=t, ncycle=ncycle, dt=dt, nmb=nmb, level=lloc[:, 3], dx=dx, xmin=xmin,
              data_start=data_start, ds=ds, ng=ng, n=n,
              sections=record_checkpoint_sections(pars, n, ds))


def find_checkpoints(simpath: str, batchtools: bool = True) -> list[tuple[str, list[str]]]:
  """
  Collect the checkpoints files per segment.

  Parameters:
  simpath (str): Simulation directory.
  batchtools (bool): Whether simpath holds batchtools output-XXXX segments.

  Returns:
  List of (segment, files) tuples, one per segment.
  """
  check_list = []
  for segment in find_segments(simpath, batchtools):
    rstdir = Path(segment, "rst")
    if not os.path.isdir(rstdir):
      rstdir = segment
    files = sorted(str(p) for p in [*Path(rstdir).glob("*.rst"),
                                    *Path(rstdir).glob("rank_*/*.rst")])
    check_list.append((segment, files))

  return check_list


def list_checkpoints(simpath: str, batchtools: bool = True) -> None:
  """
  Print time, dt and cycle of every checkpoint, grouped by segment.

  Parameters:
  simpath (str): Simulation directory.
  batchtools (bool): Whether simpath holds batchtools output-XXXX segments.

  Returns:
  None.
  """
  simpath = os.path.abspath(os.path.expanduser(simpath))
  print("Simulation: %s" % simpath)

  clist = find_checkpoints(simpath, batchtools)
  for segment, files in clist:
    print("\n%s  (%d checkpoint%s)" % (os.path.basename(segment), len(files),
                                       "" if len(files) == 1 else "s"))
    for path in files:
      try:
        layout = read_checkpoint_layout(path)
      except (OSError, ValueError, struct.error) as exc:
        print("  %-24s  %s" % (os.path.basename(path), exc))
        continue
      time, dt, cycle = layout["time"], layout["dt"], layout["ncycle"]
      print("  %-24s  t = %14.6f  dt = %11.4e  cycle = %9d"
            % (os.path.basename(path), time, dt, cycle))


# =============================================================
# Compute stuff from restarts (general infrastructure).
# =============================================================
def _compute_chunk_from_checkpoint(args: tuple) -> np.ndarray:
  """Pool worker: per-block rows of one quantity for a chunk of MeshBlocks."""
  path, name, gids, L = args
  block_fn, _, names = COMPUTE[name]
  fd = os.open(path, os.O_RDONLY)
  try:
    return np.vstack([block_fn(L, int(g), read_block(fd, L, int(g), names))
                      for g in gids])
  finally:
    os.close(fd)


def compute_from_checkpoints(path: str, name: str, pool) -> dict:
  """
  Compute one registered quantity from a checkpoint.

  Parameters:
  path (str): Path to the .rst checkpoint file.
  name (str): Key of COMPUTE.
  pool (multiprocessing.Pool): Worker pool.

  Returns:
  dict of time, cycle, nmb and the scalars of the quantity's reduction.
  """
  L = read_checkpoint_layout(path)
  if L["data_start"] is None:
    raise ValueError("Layout does not match file size (per-rank file?)!")
  missing = [s for s in COMPUTE[name][2] if s not in L["sections"]]
  if missing:
    raise ValueError("Sections %s not readable from this restart!" % ", ".join(missing))
  chunks = np.array_split(np.arange(L["nmb"]), max(1, L["nmb"] // 16))
  rows = np.vstack(pool.map(_compute_chunk_from_checkpoint, [(path, name, c, L) for c in chunks]))
  return dict(time=L["time"], cycle=L["ncycle"], nmb=L["nmb"],
              **COMPUTE[name][1](L, rows))


def run_compute_from_checkpoints(simpath: str, batchtools: bool, name: str, nproc: int,
                out: str) -> None:
  """
  Compute a quantity from every checkpoint and append one line per file to out.
  Files already listed in out are skipped.

  Parameters:
  simpath (str): Simulation directory.
  batchtools (bool): Whether simpath holds batchtools output-XXXX segments.
  name (str): Key of COMPUTE.
  nproc (int): Number of worker processes.
  out (str): Output file.

  Returns:
  None.
  """
  simpath = os.path.abspath(os.path.expanduser(simpath))
  files = [p for _, fs in find_checkpoints(simpath, batchtools) for p in fs]
  done = set()
  if os.path.exists(out):
    with open(out) as f:
      done = {ln.split()[0] for ln in f if ln.strip() and not ln.startswith("#")}
  new = not os.path.exists(out) or os.path.getsize(out) == 0
  with Pool(nproc) as pool, open(out, "a") as fo:
    for path in files:
      if path in done:
        continue
      t0 = _time.time()
      try:
        res = compute_from_checkpoints(path, name, pool)
      except (OSError, ValueError, struct.error) as exc:
        print("  %-24s  %s" % (os.path.basename(path), exc), file=sys.stderr)
        continue
      if new:
        fo.write("# file " + " ".join(res) + "\n")
        new = False
      fo.write(path + " " + " ".join(_fmt(v) for v in res.values()) + "\n")
      fo.flush()
      print("  %-24s  t = %14.6f  (%.0fs)"
            % (os.path.basename(path), res["time"], _time.time() - t0))


# =============================================================
# Separate computation functions.
# =============================================================
# For new computations add a XXX_block and XXX_reduce function, similar 
# to the already existing ones.
def read_block(fd: int, L: dict, gid: int, names) -> dict:
  """
  Read named sections of one MeshBlock record.

  Parameters:
  fd (int): File descriptor of the open .rst file.
  L (dict): Layout from read_checkpoint_layout().
  gid (int): Global MeshBlock ID.
  names: Section names (keys of L["sections"]), e.g. ("mhd", "b1").

  Returns:
  dict name -> array, e.g. mhd (nmhd, n3, n2, n1), b1 (n3, n2, n1+1),
  b2 (n3, n2+1, n1), b3 (n3+1, n2, n1).
  """
  base = L["data_start"] + gid * L["ds"]
  out = {}
  for name in names:
    off, shape = L["sections"][name]
    raw = os.pread(fd, 8 * int(np.prod(shape)), base + off)
    out[name] = np.frombuffer(raw, "<f8").reshape(shape)
  return out

# ------------------------ div(B) --------------------------
# Compute the div(B) violation similar to AthenaK.
BFLOOR = 1e-12
def divb_block(L: dict, gid: int, d: dict) -> np.ndarray:
  """
  Per-block divB partials of one MeshBlock.

  Parameters:
  L (dict): Layout from read_checkpoint_layout().
  gid (int): Global MeshBlock ID.
  d (dict): Sections b1, b2, b3 from read_block().

  Returns:
  (max|divB|, sum|divB| dV, max|B|, sum(|B|/dx) dV, maxface, finite).
  """
  n1, n2, n3 = L["n"]
  if n2 <= 1 or n3 <= 1:
    raise ValueError("divb needs 3D MeshBlocks")
  ng = L["ng"]
  ci, cj, ck = slice(ng, n1 - ng), slice(ng, n2 - ng), slice(ng, n3 - ng)
  pi, pj, pk = (slice(ng + 1, n1 - ng + 1), slice(ng + 1, n2 - ng + 1),
                slice(ng + 1, n3 - ng + 1))
  dx1, dx2, dx3 = L["dx"][gid]
  b1, b2, b3 = d["b1"], d["b2"], d["b3"]
  b1l, b1r = b1[ck, cj, ci], b1[ck, cj, pi]
  b2l, b2r = b2[ck, cj, ci], b2[ck, pj, ci]
  b3l, b3r = b3[ck, cj, ci], b3[pk, cj, ci]
  d = np.abs((b1r - b1l) / dx1 + (b2r - b2l) / dx2 + (b3r - b3l) / dx3)
  bm = np.sqrt((0.5 * (b1l + b1r)) ** 2 + (0.5 * (b2l + b2r)) ** 2
               + (0.5 * (b3l + b3r)) ** 2)
  fs = ((np.abs(b1l) + np.abs(b1r)) / dx1 + (np.abs(b2l) + np.abs(b2r)) / dx2
        + (np.abs(b3l) + np.abs(b3r)) / dx3)
  strong = bm >= BFLOOR * bm.max()
  with np.errstate(invalid="ignore", divide="ignore"):
    face = np.where(strong & (fs > 0), d / fs, 0.0)
  dxm = (dx1 * dx2 * dx3) ** (1.0 / 3.0)
  dv = dx1 * dx2 * dx3
  finite = all(np.isfinite(x).all() for x in (b1, b2, b3))
  return np.array([d.max(), d.sum() * dv, bm.max(), (bm / dxm).sum() * dv,
                   face.max(), float(finite)])


def divb_reduce(L: dict, rows: np.ndarray) -> dict:
  """
  Global divB metrics from the per-block rows of divb_block().

  Parameters:
  L (dict): Layout from read_checkpoint_layout().
  rows (np.ndarray): Per-block rows in gid order, shape (nmb, 6).

  Returns:
  dict of max_abs, max_rel, L1_rel, maxface, finite and the worst block.
  """
  dxm = np.cbrt(L["dx"].prod(axis=1))
  ok = rows[:, 2] >= BFLOOR * rows[:, 2].max()
  with np.errstate(invalid="ignore", divide="ignore"):
    rel = np.where(ok & (rows[:, 2] > 0), rows[:, 0] * dxm / rows[:, 2], 0.0)
  ib = int(np.argmax(rel))
  bsum = rows[:, 3].sum()
  return dict(max_abs=rows[:, 0].max(), max_rel=rel[ib],
              L1_rel=rows[:, 1].sum() / bsum if bsum > 0 else 0.0,
              maxface=rows[ok, 4].max(), finite=int(rows[:, 5].all()),
              worst_level=int(L["level"][ib]), worst_x1min=L["xmin"][ib, 0],
              worst_x2min=L["xmin"][ib, 1], worst_x3min=L["xmin"][ib, 2])


# =============================================================
# Collect computation functions (and helpers).
# =============================================================
# To add new computations, one needs to define a
# XXX_block and XXX_reduce function above and add that
# with a key, and the record sections it reads, to COMPUTE.
# With --compute "key" one can then start the computation
# from the CLI. Also add the fields that are needed.
COMPUTE = {"divb": (divb_block, divb_reduce, ("b1", "b2", "b3"))}
def _fmt(v) -> str:
  return "%d" % v if isinstance(v, (int, np.integer)) else "%.6e" % v


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> int:
  """
  Command-line entry point of kplot-checkpoints.

  Parameters:
  argv (list[str]): Command-line arguments (default: sys.argv).

  Returns:
  Exit code (0 on success).
  """
  parser = argparse.ArgumentParser(
    prog="kplot-checkpoints",
    description="List the restart checkpoints of each output-XXXX segment of "
                "an AthenaK simulation, or compute a quantity from them.")
  parser.add_argument("simpath", nargs="?", default=".",
                      help="Simulation directory (default: current directory)")
  parser.add_argument("--batchtools", action=argparse.BooleanOptionalAction, default=True,
                      help="Read checkpoints from output-XXXX subdirs of simpath "
                           "(default); --no-batchtools reads them from simpath")
  parser.add_argument("--compute", choices=sorted(COMPUTE),
                      help="Compute a quantity from every checkpoint instead of listing")
  parser.add_argument("--nproc", type=int, default=16,
                      help="Worker processes for --compute (default: 16)")
  parser.add_argument("--out",
                      help="Output file for --compute (default: <name>_rst.txt)")
  args = parser.parse_args(argv)

  if not os.path.isdir(args.simpath):
    print("ERROR: %s is not a directory" % args.simpath, file=sys.stderr)
    return 1
  if args.compute:
    run_compute_from_checkpoints(args.simpath, args.batchtools, args.compute, args.nproc,
                args.out or "%s_rst.txt" % args.compute)
  else:
    list_checkpoints(args.simpath, args.batchtools)
  return 0


if __name__ == "__main__":
  sys.exit(main())
