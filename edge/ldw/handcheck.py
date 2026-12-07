"""Frame strips for checking warnings by eye (standard library + the host's ffmpeg).

  python3 -m edge.ldw.handcheck --which comma|vn [--n 20] [--seed 0]

Takes a random sample of the warnings in <ldw-dir>/warnings_<which>.json and writes, for each, one JPEG with four
frames (t-1.5, t-0.75, t, t+0.75 s) to <ldw-dir>/handcheck/<which>/. The verdicts are written by hand to
results/ldw_handcheck.json: drift (the car really drifted toward the line), lane_change (it crossed into
the next lane), false (no real approach to a line: geometry error).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path


def strip(video: Path, t: float, out: Path) -> None:
    start = max(0.0, t - 1.5)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-i", str(video), "-vf",
                    "fps=4/3,scale=480:-1,tile=4x1", "-frames:v", "1", str(out)], check=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ldw-dir", type=Path, default=Path("data/ldw"))
    ap.add_argument("--footage", type=Path, default=Path("footage"))
    ap.add_argument("--which", choices=["comma", "vn"], required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    warns = json.loads((a.ldw_dir / f"warnings_{a.which}.json").read_text())
    random.Random(a.seed).shuffle(warns)
    out = a.ldw_dir / "handcheck" / a.which
    out.mkdir(parents=True, exist_ok=True)
    for w in sorted(warns[: a.n], key=lambda w: (w.get("segment") or w.get("video"), w["t"])):
        if a.which == "comma":
            video, key = a.ldw_dir / "comma2k19" / w["segment"] / "video.mp4", w["segment"][-22:]
        else:
            video, key = a.footage / f"{w['video']}.mp4", w["video"]
        f = out / f"{key}_{w['t']:07.2f}_{w['side']}.jpg"
        strip(video, w["t"], f)
        print(f.name, json.dumps(w))


if __name__ == "__main__":
    main()
