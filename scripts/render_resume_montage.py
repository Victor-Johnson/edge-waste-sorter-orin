"""Render a 60-second silent portfolio montage from saved project evidence."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from render_portfolio_demo import BG, GREEN, MEDIA, ROOT, caption, encode, title


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def clip(source: Path, start: int, duration: int, out: Path) -> None:
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(start),
         "-i", str(source), "-t", str(duration), "-vf", "fps=25,scale=1280:720,setsar=1",
         "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "21",
         "-pix_fmt", "yuv420p", str(out)])


def still(source: Path, duration: int, out: Path) -> None:
    encode([["-loop", "1", "-framerate", "25", "-i", str(source)]],
           "[0:v]scale=1280:720,setsar=1[v]", duration, out)


def tracker_comparison(folder: Path, default: Path, no_gmc: Path, out: Path) -> None:
    labels = [
        title(caption(folder, "tracker_a", "DEFAULT TRACKER"), size=18, x=16, y=10, box=True),
        title(caption(folder, "tracker_b", "NO CAMERA-MOTION COMPENSATION"), size=17, x=376, y=10, box=True),
        title(caption(folder, "tracker_k", "TRACKER PROFILE"), size=20, x=760, y=70, colour=GREEN),
        title(caption(folder, "tracker_h", "10.91  to  15.13\nframes / second"), size=37, x=760, y=140),
        title(caption(folder, "tracker_m", "Measured on the same 280-frame\nWaRP-D replay, with profiling on."),
              size=21, x=760, y=280),
        title(caption(folder, "tracker_l", "Both views use one real-motion clip.\nSpeed is from the separate replay.\nIdentity quality needs more labels."),
              size=21, x=760, y=440),
        title(caption(folder, "tracker_c", "Footage: Peter Hanzo / Pexels"),
              size=16, x=760, y=655, colour=GREEN),
    ]
    graph = ("[0:v]fps=25,scale=360:640,setsar=1[a];"
             "[1:v]fps=25,scale=360:640,setsar=1[b];"
             "[a][b]hstack=inputs=2[duo];"
             f"color=c={BG}:s=1280x720:r=25:d=9[base];"
             "[base][duo]overlay=0:55:shortest=1[screen];"
             f"[screen]{','.join(labels)}[v]")
    encode([["-t", "9", "-i", str(default)], ["-t", "9", "-i", str(no_gmc)]],
           graph, 9, out)


def closing(folder: Path, out: Path) -> None:
    labels = [
        title(caption(folder, "end_k", "EDGE WASTE SORTER  /  JETSON ORIN NANO"),
              size=24, x=95, y=95, colour=GREEN),
        title(caption(folder, "end_h", "From model export\nto decisions on device."),
              size=54, x=95, y=170),
        title(caption(folder, "end_b", "28 classes  •  FP16 TensorRT  •  tracking  •  review policy"),
              size=24, x=95, y=410),
        title(caption(folder, "end_f", "Advisory prototype. No actuator. Labelled routing evaluation is next."),
              size=18, x=95, y=640, colour=GREEN),
    ]
    graph = f"color=c={BG}:s=1280x720:r=25:d=6,{','.join(labels)}[v]"
    encode([], graph, 6, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=MEDIA / "videos/03-resume-story-montage.mp4")
    args = parser.parse_args()
    primary = MEDIA / "videos/01-edge-sorter-demo.mp4"
    default = MEDIA / "videos/tracker_review/real_motion_default.mp4"
    no_gmc = MEDIA / "videos/tracker_review/real_motion_no_gmc.mp4"
    accuracy = MEDIA / "photos/02-accuracy-parity.png"
    latency = MEDIA / "photos/03-latency-scopes.png"
    for source in (primary, default, no_gmc, accuracy, latency):
        if not source.is_file():
            raise FileNotFoundError(source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="edge-resume-", dir=args.out.parent) as tmp:
        folder = Path(tmp)
        pieces = [folder / f"{index:02}.mp4" for index in range(8)]
        clip(primary, 0, 6, pieces[0])
        clip(primary, 6, 7, pieces[1])
        clip(primary, 13, 9, pieces[2])
        tracker_comparison(folder, default, no_gmc, pieces[3])
        clip(primary, 22, 7, pieces[4])
        still(accuracy, 7, pieces[5])
        still(latency, 9, pieces[6])
        closing(folder, pieces[7])
        listing = folder / "segments.txt"
        listing.write_text("".join(f"file '{part}'\n" for part in pieces))
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
             "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags",
             "+faststart", str(args.out)])
    print(json.dumps({"out": str(args.out), "duration_s": 60,
                      "scope": "Silent edited montage; tracker speed from a separate replay; no actuator"},
                     indent=2))


if __name__ == "__main__":
    main()
