"""Build movies from rendered frame series."""

# =============================================================
# Modules.
# =============================================================
# Built-in libraries.
import shutil
import struct
import subprocess
from pathlib import Path
import argparse

# KPlot utility.
from kplot.utils.style import _style, _DIM, _BOLD


# =============================================================
# Movie functions.
# =============================================================
def _png_size(path: Path) -> tuple[int, int]:
  """Width and height of a PNG, read from header."""
  with open(path, "rb") as f:
    return struct.unpack(">II", f.read(24)[16:24])


def make_movies(figpath: Path, outdir: Path, prefix: str = "", fps: int = 12,
                stride: int = 1, delete_frames: bool = False) -> None:
  """
  Build one MP4 per frame folder <figpath>/<series>/*_NNNNN.png.

  Parameters:
  figpath       (Path): Directory holding the frame folder.
  outdir        (Path): Directory for the movies.
  prefix         (str): Prefix of the movie names.
  fps            (int): Frames per second.
  stride         (int): Use every stride-th frame.
  delete_frames (bool): Delete the frames of a movie once it is written.

  Returns:
  None.
  """
  if shutil.which("ffmpeg") is None:
    print(f"  {_style('$', _DIM)} Skipping movies: ffmpeg not found!")
    return
  outdir.mkdir(parents=True, exist_ok=True)

  for folder in sorted(d for d in figpath.iterdir() if d.is_dir()):
    frames = sorted(folder.glob("*_[0-9][0-9][0-9][0-9][0-9].png"))
    if not frames:
      continue
    used = frames[::stride]

    try:
      sizes = [_png_size(f) for f in used]
    except struct.error:
      print(f"  {_style('$', _DIM)} Warning: no movie for {_style(folder.name, _BOLD)}: broken frame!")
      continue
    w, h = (max(s[i] for s in sizes) + 1 & ~1 for i in (0, 1))

    movie = outdir / f"{prefix}_{folder.name}.mp4".lstrip("_")
    tmp   = movie.with_name(f"tmp_{movie.name}")
    cmd   = ["ffmpeg", "-y", "-loglevel", "error", "-xerror",
             "-f", "image2pipe", "-framerate", str(fps), "-c:v", "png", "-i", "-",
             "-vf", f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:white",
             "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(tmp)]
    ffmpeg = subprocess.run(cmd, input=b"".join(f.read_bytes() for f in used),
                            stderr=subprocess.PIPE)
    if ffmpeg.returncode != 0 or ffmpeg.stderr:
      print(f"  {_style('$', _DIM)} Warning: no movie for {_style(folder.name, _BOLD)}: {ffmpeg.stderr.decode().strip()}")
      tmp.unlink(missing_ok=True)
      continue
    tmp.replace(movie)
    print(f"  {_style('$', _DIM)} Saved {_style(movie.name, _BOLD)} ({_style(len(used), _BOLD)} frames)!")

    if delete_frames:
      for f in frames:
        f.unlink()
      if not any(folder.iterdir()):
        folder.rmdir()
      
  if delete_frames and not any(figpath.iterdir()):
    figpath.rmdir()


# =============================================================
# Main.
# =============================================================
def main(argv: list[str] | None = None) -> None:
  """CLI wrapper for movie builder."""
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--figpath", type=Path, required=True, help="Directory of the frame folders.")
  p.add_argument("--outdir", type=Path, default=None,
                 help="Directory for the movies. Default: <figpath>/all_movies.")
  p.add_argument("--prefix", default="", help="Prefix of the movie names.")
  p.add_argument("--fps", type=int, default=12, help="Frames per second. Default: 12.")
  p.add_argument("--stride", type=int, default=1, help="Use every stride-th frame. Default: 1.")
  p.add_argument("--delete-frames", action="store_true",
                 help="Delete the frames of a movie once it is written.")
  args = p.parse_args(argv)
  if not args.figpath.is_dir():
    raise SystemExit(f"ERROR: {args.figpath} is not a directory!")
  make_movies(args.figpath, args.outdir or args.figpath / "all_movies", args.prefix,
              args.fps, args.stride, args.delete_frames)
  

if __name__ == "__main__":
  main()