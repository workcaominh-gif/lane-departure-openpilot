"""Fetch single files out of the comma2k19 chunk archives on Hugging Face without downloading the 9 GB zips.

comma2k19 (commaai/comma2k19, MIT licence): 33 h of California highway commute, 1-minute segments, each with
`video.hevc` (1164x874, 20 fps), `processed_log/CAN/...` and `global_pose/...`. The zip's central directory is read
with HTTP range requests and only the wanted members are fetched. Standard library only.

  python -m edge.ldw.fetch_comma2k19 list  --chunk 1                     # print the segments in a chunk
  python -m edge.ldw.fetch_comma2k19 can   --chunk 1 --out DIR           # CAN speed + raw CAN of every segment
  python -m edge.ldw.fetch_comma2k19 video --chunk 1 --out DIR SEG [...] # video.hevc of the given segments
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

URL = "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_{chunk}.zip"


def _get(url: str, a: int, b: int, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:  # network hiccup: retry with back-off
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))
    raise RuntimeError("unreachable")


def _size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def entries(url: str) -> dict[str, tuple[int, int, int, int]]:
    """name -> (method, compressed size, uncompressed size, local header offset). Handles zip64."""
    size = _size(url)
    tail = _get(url, size - 65536, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    eocd = tail[i:]
    n = struct.unpack("<H", eocd[10:12])[0]
    cd_size, cd_off = struct.unpack("<II", eocd[12:20])
    if cd_off == 0xFFFFFFFF or n == 0xFFFF:
        j = tail.rfind(b"PK\x06\x06")
        z = tail[j:]
        cd_size, cd_off = struct.unpack("<QQ", z[40:56])
    cd = _get(url, cd_off, cd_off + cd_size - 1)
    out, p = {}, 0
    while p < len(cd) and cd[p : p + 4] == b"PK\x01\x02":
        meth = struct.unpack("<H", cd[p + 10 : p + 12])[0]
        csz, usz = struct.unpack("<II", cd[p + 20 : p + 28])
        nl, el, cl = struct.unpack("<HHH", cd[p + 28 : p + 34])
        off = struct.unpack("<I", cd[p + 42 : p + 46])[0]
        name = cd[p + 46 : p + 46 + nl].decode()
        extra = cd[p + 46 + nl : p + 46 + nl + el]
        q, vals = 0, []
        while q < len(extra):
            hid, hl = struct.unpack("<HH", extra[q : q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hl // 8), extra[q + 4 : q + 4 + hl]))
            q += 4 + hl
        if usz == 0xFFFFFFFF:
            usz = vals.pop(0)
        if csz == 0xFFFFFFFF:
            csz = vals.pop(0)
        if off == 0xFFFFFFFF:
            off = vals.pop(0)
        out[name] = (meth, csz, usz, off)
        p += 46 + nl + el + cl
    return out


def member(url: str, ent: tuple[int, int, int, int]) -> bytes:
    meth, csz, _, off = ent
    h = _get(url, off, off + 29)
    nl, el = struct.unpack("<HH", h[26:30])
    data = _get(url, off + 30 + nl + el, off + 30 + nl + el + csz - 1)
    return zlib.decompress(data, -15) if meth == 8 else data


def segments(ents: dict) -> list[str]:
    return sorted({n.rsplit("/", 1)[0] for n in ents if n.endswith("/video.hevc")})


CAN_FILES = (
    "processed_log/CAN/speed/t",
    "processed_log/CAN/speed/value",
    "processed_log/CAN/raw_can/t",
    "processed_log/CAN/raw_can/address",
    "processed_log/CAN/raw_can/data",
    "processed_log/CAN/steering_angle/t",
    "processed_log/CAN/steering_angle/value",
    "global_pose/frame_times",
)


def _safe(seg: str) -> str:
    return seg.replace("|", "_").replace("/", "__")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "can", "video"])
    ap.add_argument("segments", nargs="*")
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    url = URL.format(chunk=a.chunk)
    ents = entries(url)
    segs = segments(ents)
    if a.cmd == "list":
        for s in segs:
            print(s, ents[s + "/video.hevc"][1])
        return
    want = a.segments or segs
    if a.limit:
        want = want[: a.limit]
    for seg in want:
        d = a.out / _safe(seg)
        d.mkdir(parents=True, exist_ok=True)
        files = CAN_FILES if a.cmd == "can" else ("video.hevc",)
        for f in files:
            name = f"{seg}/{f}"
            dest = d / f.replace("/", "__")
            if dest.exists() or name not in ents:
                continue
            dest.write_bytes(member(url, ents[name]))
        print(seg, file=sys.stderr)


if __name__ == "__main__":
    main()
