"""Speed and turn-signal ground truth from comma2k19 CAN logs (standard library only).

The chunk-1 car (dongle b0c9d2329ad1606b) is a Toyota (RAV4 messages: 0x24, 0xAA, 0xB4, 0x2E4). Turn signal:
message 0x614 STEERING_LEVERS, signal TURN_SIGNALS, Motorola start bit 29, 2 bits (opendbc toyota_*_pt.dbc):
1 = left, 2 = right, 3 = off. It is sent on change and every ~5 s, so the state holds between messages.
Times are made relative to the segment's first video frame (global_pose/frame_times).
"""

from __future__ import annotations

import ast
import struct
from pathlib import Path

TURN_ADDR = 0x614


def load_npy(path: Path) -> list:
    b = Path(path).read_bytes()
    if b[6] == 1:
        hl = struct.unpack("<H", b[8:10])[0]
        start = 10
    else:
        hl = struct.unpack("<I", b[8:12])[0]
        start = 12
    h = ast.literal_eval(b[start : start + hl].decode())
    d = b[start + hl :]
    shape = h["shape"]
    n = 1
    for s in shape:
        n *= s
    dt = h["descr"]
    if dt == "<i8":
        return list(struct.unpack(f"<{n}q", d[: 8 * n]))
    if dt == "<f8":
        return list(struct.unpack(f"<{n}d", d[: 8 * n]))
    if dt == "|S8":
        return [d[i * 8 : i * 8 + 8] for i in range(n)]
    raise ValueError(f"unsupported dtype {dt}")


def turn_state(data: bytes) -> str:
    v = (data[3] >> 4) & 0b11
    return {1: "left", 2: "right"}.get(v, "off")


def segment_truth(seg_dir: Path) -> dict:
    """{'t0', 'duration', 'speed': [(t, kmh)], 'blinks': [(t_on, t_off, side)]} with t relative to the first frame."""
    seg_dir = Path(seg_dir)
    f = lambda name: seg_dir / name.replace("/", "__")  # noqa: E731
    frames = load_npy(f("global_pose/frame_times"))
    t0 = frames[0]
    st = load_npy(f("processed_log/CAN/speed/t"))
    sv = load_npy(f("processed_log/CAN/speed/value"))
    speed = [(t - t0, v * 3.6) for t, v in zip(st, sv, strict=True)]  # m/s -> km/h
    addr = load_npy(f("processed_log/CAN/raw_can/address"))
    tt = load_npy(f("processed_log/CAN/raw_can/t"))
    data = load_npy(f("processed_log/CAN/raw_can/data"))
    events = [(tt[i] - t0, turn_state(data[i])) for i in range(len(addr)) if addr[i] == TURN_ADDR]
    events.sort()
    blinks, cur, since = [], "off", None
    for t, s in events:
        if s != cur:
            if cur != "off" and since is not None:
                blinks.append((since, t, cur))
            cur, since = s, t
    if cur != "off" and since is not None:
        blinks.append((since, frames[-1] - t0, cur))
    return {"t0": t0, "duration": frames[-1] - t0, "speed": speed, "blinks": blinks}


def speed_at(speed: list[tuple[float, float]], t: float) -> float | None:
    if not speed:
        return None
    lo, hi = 0, len(speed) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if speed[mid][0] < t:
            lo = mid + 1
        else:
            hi = mid
    return speed[lo][1]
