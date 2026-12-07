"""Demo moments for the site: lane overlay frames + offset series + where the warning fired (runs in Docker).

  python -m edge.ldw.demo --moments MOMENTS.json --out-dir /data/ldw/demo

MOMENTS.json: [{"id", "video" (path in the container), "segment" (comma2k19 folder, for CAN speed), "t0", "t1",
"camera", "title"}]. For each moment: <out>/<id>/%04d.jpg (480 px wide, lane lines, the car's centre, the warning
banner) and <out>/<id>.json (per frame: t, offset, margins, TLC, warning). The host encodes the JPEGs to H.264
(edge/ldw/build_demo.sh) because this image has no ffmpeg.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from edge.ldw.comma_can import segment_truth, speed_at
from edge.ldw.departure import DepartureDetector, LaneFrame
from edge.ldw.lanes import LaneGeometryTracker, canvas
from edge.ldw.run_video import make_camera


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moments", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", type=Path, default=Path("/data/ldw/models"))
    ap.add_argument("--size", default="small")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--warmup", type=float, default=3.0, help="seconds run before t0 so the trackers settle")
    a = ap.parse_args(argv)
    import onnxruntime as ort

    net = ort.InferenceSession(str(a.models / f"twinlite_{a.size}_lane.onnx"), providers=["CPUExecutionProvider"])
    for m in json.loads(a.moments.read_text()):
        truth = segment_truth(Path(m["segment"])) if m.get("segment") else None
        cap = cv2.VideoCapture(m["video"])
        vfps = m.get("video_fps") or cap.get(cv2.CAP_PROP_FPS) or 30
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cam = make_camera(m.get("camera", "comma"), w, h)
        tracker, det = LaneGeometryTracker(cam), DepartureDetector()
        step = max(1, round(vfps / a.fps))
        start = max(0.0, m["t0"] - a.warmup)
        i = int(start * vfps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        out = a.out_dir / m["id"]
        out.mkdir(parents=True, exist_ok=True)
        series, k = [], 0
        while i <= m["t1"] * vfps:
            if not cap.grab():
                break
            if i % step == 0:
                _, bgr = cap.retrieve()
                t = i / vfps
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cv_in = canvas(rgb, cam, cv2)
                prob = net.run(None, {"image": cv_in.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0, 12:372]
                luma = (cv_in[12:372] @ np.array([0.299, 0.587, 0.114], np.float32)) / 255
                g = tracker.update(t, prob, luma)
                sp = speed_at(truth["speed"], t) if truth else None
                d = det.update(LaneFrame(t, g.left_m, g.right_m, g.confidence, g.left_marked, g.right_marked,
                                         g.left_dashed, g.right_dashed), sp if truth else 80.0)
                if t >= m["t0"]:
                    img = bgr.copy()
                    for side, uv in g.lines_img or []:
                        col = (0, 0, 255) if d.warning == side else (80, 220, 80)
                        cv2.polylines(img, [np.array(uv, np.int32).reshape(-1, 1, 2)], False, col, 7, cv2.LINE_AA)
                    if d.warning:
                        cv2.rectangle(img, (0, 0), (w, int(h * 0.09)), (0, 0, 200), -1)
                        cv2.putText(img, f"LANE DEPARTURE {d.warning.upper()}", (int(w * 0.03), int(h * 0.065)),
                                    cv2.FONT_HERSHEY_SIMPLEX, w / 900, (255, 255, 255), max(2, w // 400), cv2.LINE_AA)
                    small = cv2.resize(img, (480, int(480 * h / w)), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(out / f"{k:04d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    k += 1
                    r3 = lambda v: None if v is None else round(float(v), 3)  # noqa: E731
                    series.append({"t": round(t - m["t0"], 2), "offset_m": r3(d.offset_m),
                                   "margin_left": r3(d.margin_m.get("left")), "margin_right": r3(d.margin_m.get("right")),
                                   "tlc_left": r3(d.tlc_s.get("left")), "tlc_right": r3(d.tlc_s.get("right")),
                                   "v_mps": r3(d.lateral_speed_mps), "warning": d.warning, "onset": d.onset,
                                   "suppressed": d.suppressed, "speed_kmh": r3(sp)})
            i += 1
        (a.out_dir / f"{m['id']}.json").write_text(json.dumps({**m, "fps": vfps / step, "frames": k, "series": series}))
        print(m["id"], k, "frames,", sum(s["onset"] for s in series), "warning onsets")


if __name__ == "__main__":
    main()
