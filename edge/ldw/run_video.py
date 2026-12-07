"""Run TwinLiteNet+ on a video and write per-frame lane geometry (JSON lines). Runs inside Docker (torch).

  python -m edge.ldw.run_video VIDEO --out OUT.jsonl [--size small] [--fps 10] [--camera comma|dashcam]
                               [--start S --duration D] [--overlay-dir DIR --overlay-times 12.5,40] [--lines]

Each line: {"t", "left_m", "right_m", "confidence", "left_marked", "right_marked", "left_dashed", "right_dashed",
"b", "c", "horizon_y", "scale", "width_raw"}; the decision (edge/ldw/departure.py) is run afterwards on these files
(edge/ldw/evaluate.py), so its thresholds can be changed without rerunning the model. With `--lines` each line also
has "lines": {"left": [[u, v], ...], "right": [...]}, the fitted lane-line points in the frame as fractions of its
width and height (at most 24 points per line).
Model: TwinLiteNet+ (MIT, chequanghuy/TwinLiteNetPlus @ 90f1b86) exported by edge/ldw/export_onnx.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from edge.ldw.lanes import Camera, LaneGeometryTracker, canvas

CAMERAS = {
    # comma2k19: EON road camera, 1164x874, focal 910 px; mounted at about 1.22 m
    "comma": dict(focal_px=910.0, height_m=1.22, horizon_frac=0.48),
    # unknown dashcam (third-party dashcam): ~100 deg horizontal field of view, lateral scale from the lane width (auto_scale)
    "dashcam": dict(focal_px=None, height_m=1.3, horizon_frac=0.55, auto_scale=True),
}


def load_model(lane_root: Path, size: str):
    """PyTorch network (export only; runs use the ONNX file from edge/ldw/export_onnx.py)."""
    import torch

    sys.path.insert(0, str(lane_root / "vendor/twinlitenetplus"))
    from model.model import TwinLiteNetPlus  # noqa: E402  (vendor code)

    class Cfg:
        config = size

    net = TwinLiteNetPlus(Cfg())
    state = torch.load(lane_root / f"export/twinlitenetplus_{size}.pth", map_location="cpu", weights_only=True)
    net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return net.eval()


def make_camera(kind: str, w: int, h: int) -> Camera:
    p = dict(CAMERAS[kind])
    if p.get("focal_px") is None:
        p["focal_px"] = (w / 2) / np.tan(np.radians(50))
    band_h = w * 9 / 16
    top = int(max(0, (h - band_h) / 2))
    return Camera(width=w, height=h, band_top=top, **p)


def draw_overlay(rgb: np.ndarray, geo, path: Path) -> None:
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    colours = {"left": (60, 200, 255), "right": (255, 160, 60)}
    for side, uv in geo.lines_img or []:
        pts = np.array(uv, np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, colours[side], 6, cv2.LINE_AA)
    cv2.line(img, (0, int(geo.horizon_y)), (img.shape[1], int(geo.horizon_y)), (80, 80, 80), 1)
    h, w = img.shape[:2]
    scale = 640 / w
    img = cv2.resize(img, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 72])


def lines_norm(lines_img, w: int, h: int, max_points: int = 24) -> dict:
    """Lane-line points as fractions of the frame, thinned to at most `max_points` per line."""
    out = {}
    for side, uv in lines_img or []:
        k = max(1, -(-len(uv) // max_points))
        pts = list(uv[::k])
        if uv and pts[-1] != uv[-1]:
            pts.append(uv[-1])
        out[side] = [[round(u / w, 4), round(v / h, 4)] for u, v in pts]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", default="small", choices=["nano", "small", "medium"])
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--camera", default="dashcam", choices=list(CAMERAS))
    ap.add_argument("--video-fps", type=float, default=0.0, help="override (raw .hevc has no timing)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--models", type=Path, default=Path("/data/ldw/models"), help="twinlite_<size>_lane.onnx here")
    ap.add_argument("--overlay-dir", type=Path)
    ap.add_argument("--overlay-every", type=float, default=0.0, help="save an overlay JPEG every N seconds")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lines", action="store_true", help="also write the lane-line points (fractions of the frame)")
    a = ap.parse_args(argv)
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    net = ort.InferenceSession(str(a.models / f"twinlite_{a.size}_lane.onnx"), so, providers=["CPUExecutionProvider"])
    cap = cv2.VideoCapture(str(a.video))
    vfps = a.video_fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam = make_camera(a.camera, w, h)
    tracker = LaneGeometryTracker(cam)
    step = max(1, round(vfps / a.fps))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.overlay_dir:
        a.overlay_dir.mkdir(parents=True, exist_ok=True)
    first = int(a.start * vfps)
    last = int((a.start + a.duration) * vfps) if a.duration else 1 << 40
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    i, n, model_s, next_overlay = first, 0, 0.0, a.start
    with a.out.open("w") as fh:
        fh.write(json.dumps({"meta": {"video": a.video.name, "size": a.size, "fps": vfps / step, "camera": a.camera,
                                      "width": w, "height": h, "focal_px": cam.focal_px, "height_m": cam.height_m}}) + "\n")
        while i < last:
            ok = cap.grab()
            if not ok:
                break
            if (i - first) % step == 0:
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                t = i / vfps
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cv_in = canvas(rgb, cam, cv2)
                x = cv_in.transpose(2, 0, 1)[None].astype(np.float32) / 255
                t0 = time.perf_counter()
                prob = net.run(None, {"image": x})[0][0, 12:372]
                model_s += time.perf_counter() - t0
                luma = (cv_in[12:372] @ np.array([0.299, 0.587, 0.114], np.float32)) / 255
                geo = tracker.update(t, prob, luma)
                row = geo.as_dict()
                if a.lines:
                    row["lines"] = lines_norm(geo.lines_img, w, h)
                fh.write(json.dumps(row) + "\n")
                if a.overlay_dir and a.overlay_every and t >= next_overlay:
                    draw_overlay(rgb, geo, a.overlay_dir / f"{t:08.2f}.jpg")
                    next_overlay = t + a.overlay_every
                n += 1
            i += 1
    print(json.dumps({"video": str(a.video), "frames": n, "model_ms_mean": round(1000 * model_s / max(n, 1), 1)}))


if __name__ == "__main__":
    main()
