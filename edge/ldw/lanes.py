"""Lane geometry from TwinLiteNet+'s lane mask: the reference for what the phones compute (runs in Docker).

Same model and input as the apps (ios/export_lane_twinlite.py, LaneDetector.swift): a 16:9 band of the frame
resized to 640x360 and padded to 640x384 with gray 114; output per-pixel lane-line probability. Then, simpler than
the apps' LaneMask/LaneModel but the same idea:

1. rows of the band every 4 px from the bottom up to the horizon: runs of lane probability > 0.5, their centres;
2. runs linked bottom-up into line tracks (greedy nearest x, tolerance growing with distance from the horizon);
3. flat-road back-projection: X = (u − cx)·h / (v − v_h), Z = f·h / (v − v_h) (h camera height, f focal length in
   pixels, v_h horizon row; lateral X does not depend on f). The horizon is the tracked vanishing point of our two
   lines (median of the last pairs), starting from `horizon_frac`;
4. each track fitted x = a + b·z + c·z² over 3..40 m (nearer points weighted more, as LaneModel.fit); the nearest
   track with a < 0 is our left line, with a > 0 our right line; both refitted jointly with a shared b, c when the
   pair is 2.4..4.8 m wide; a missing side is placed one remembered width away and flagged unmarked;
5. dashed or solid from the track's paint coverage along its rows.

Unknown cameras (third-party dashcam): `auto_scale` rescales lateral metres so the running median lane width is 3.5 m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

STEP = 4  # rows of the 640x360 band between samples


@dataclass
class Camera:
    width: int
    height: int
    focal_px: float  # in original-frame pixels
    height_m: float = 1.3
    horizon_frac: float = 0.5  # starting horizon row as a fraction of the frame height
    band_top: int = 0  # first frame row of the 16:9 band fed to the model
    auto_scale: bool = False

    @property
    def band_h(self) -> float:
        return self.width * 9 / 16


def canvas(frame_rgb: np.ndarray, cam: Camera, cv2) -> np.ndarray:
    """640x384 uint8 RGB canvas as the apps build it."""
    band = frame_rgb[cam.band_top : cam.band_top + int(round(cam.band_h))]
    out = np.full((384, 640, 3), 114, np.uint8)
    out[12:372] = cv2.resize(band, (640, 360), interpolation=cv2.INTER_LINEAR)
    return out


def runs_in_row(row: np.ndarray, thr: float = 0.5) -> list[float]:
    on = row > thr
    if not on.any():
        return []
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(s + e - 1) / 2 for s, e in zip(starts, ends, strict=True) if e - s <= 40]


def tracks(lane: np.ndarray, horizon_y: float, thr: float = 0.5) -> list[list[tuple[float, float]]]:
    """lane: 360x640 probabilities of the band. Returns tracks of (x, y) band pixels, bottom-up."""
    out: list[list[tuple[float, float]]] = []
    live: list[int] = []  # indices of tracks still growing
    for y in range(358, max(int(horizon_y) + 6, 20), -STEP):
        xs = runs_in_row(lane[y], thr)
        used = set()
        nxt = []
        for ti in live:
            tx, ty = out[ti][-1]
            tol = 6 + 30 * max(0.0, (y - horizon_y)) / 360
            best, bd = None, tol
            for k, x in enumerate(xs):
                if k in used:
                    continue
                d = abs(x - tx)
                if d < bd:
                    best, bd = k, d
            if best is not None:
                used.add(best)
                out[ti].append((xs[best], float(y)))
                nxt.append(ti)
            elif ty - y <= 5 * STEP:  # a short gap (dash) keeps the track alive
                nxt.append(ti)
        for k, x in enumerate(xs):
            if k not in used:
                out.append([(x, float(y))])
                nxt.append(len(out) - 1)
        live = nxt
    return [t for t in out if len(t) >= 5]


def _wfit(z: np.ndarray, x: np.ndarray, w: np.ndarray, deg: int):
    a = np.vander(z, deg + 1, increasing=True) * w[:, None]
    sol, *_ = np.linalg.lstsq(a, x * w, rcond=None)
    return sol


@dataclass
class LaneGeometry:
    t: float
    left_m: float | None
    right_m: float | None
    confidence: float
    left_marked: bool
    right_marked: bool
    left_dashed: bool | None
    right_dashed: bool | None
    b: float = 0.0
    c: float = 0.0
    horizon_y: float = 0.0
    scale: float = 1.0
    width_raw: float | None = None
    lines_img: list | None = None  # [(side, [(u, v), ...])] in frame pixels for overlays

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "lines_img"}
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = round(v, 4)
        return d


class LaneGeometryTracker:
    def __init__(self, cam: Camera):
        self.cam = cam
        self.horizon_band = (cam.horizon_frac * cam.height - cam.band_top) * 360 / cam.band_h
        self.vps: list[float] = []
        self.width = 3.5
        self.widths: list[float] = []
        self.last_seen = {"left": -math.inf, "right": -math.inf}

    # band pixel -> frame pixel
    def _frame(self, x: float, y: float) -> tuple[float, float]:
        s = self.cam.width / 640
        return x * s, self.cam.band_top + y * self.cam.band_h / 360

    def update(self, t: float, lane: np.ndarray, luma: np.ndarray | None = None) -> LaneGeometry:
        """lane: 360x640 lane probabilities of the band; luma: the band's 360x640 brightness 0..1 (paint check)."""
        cam = self.cam
        hy = self.horizon_band
        trs = tracks(lane, hy)
        vh = cam.band_top + hy * cam.band_h / 360
        cx = cam.width / 2
        fits = []
        for tr in trs:
            pts = [self._frame(x, y) for x, y in tr]
            u = np.array([p[0] for p in pts])
            v = np.array([p[1] for p in pts])
            ok = v > vh + 2
            if ok.sum() < 4:
                continue
            u, v = u[ok], v[ok]
            z = cam.focal_px * cam.height_m / (v - vh)
            x = (u - cx) * cam.height_m / (v - vh)
            keep = (z >= 3) & (z <= 40)
            if keep.sum() < 4:
                continue
            z, x, uu, vv = z[keep], x[keep], u[keep], v[keep]
            w = 1 / (1 + z / 15)
            sol = _wfit(z, x, w, 2 if keep.sum() >= 8 else 1)
            a, b = float(sol[0]), float(sol[1])
            c = float(sol[2]) if len(sol) > 2 else 0.0
            c = max(-0.01, min(0.01, c))
            # paint along the track (as LaneDetector.paintProbability): the brightest of 5 px at the line beats both
            # flanks 7 px away by 0.045. The lane head bridges dash gaps, so the mask alone cannot tell dashed lines.
            coverage = 1.0
            if luma is not None:
                xs = np.clip(np.array([p[0] for p in tr]).round().astype(int), 7, 632)
                ys = np.array([int(p[1]) for p in tr])
                centre = np.max(np.stack([luma[ys, xs + k] for k in range(-2, 3)]), axis=0)
                flank = np.maximum(luma[ys, xs - 7], luma[ys, xs + 7])
                coverage = float(np.mean(centre - flank > 0.045))
            fits.append({"a": a, "b": b, "c": c, "z": z, "x": x, "w": w, "n": int(keep.sum()), "cov": coverage,
                         "uv": list(zip(uu.tolist(), vv.tolist(), strict=True)), "zmin": float(z.min())})
        left = [f for f in fits if -3.2 < f["a"] < 0 and f["zmin"] < 15]
        right = [f for f in fits if 0 <= f["a"] < 3.2 and f["zmin"] < 15]
        lf = max(left, key=lambda f: f["a"]) if left else None
        rf = min(right, key=lambda f: f["a"]) if right else None

        # vanishing point of our pair (image-space straight lines over the near half)
        if lf and rf:
            self._update_horizon(lf["uv"], rf["uv"])
        scale = 1.0
        if cam.auto_scale and len(self.widths) >= 20:
            scale = 3.5 / float(np.median(self.widths[-600:]))
        conf_side = {}
        for name, f in (("left", lf), ("right", rf)):
            if f:
                conf_side[name] = min(1.0, f["n"] / 12)
                self.last_seen[name] = t
        left_m = right_m = None
        b = c = 0.0
        width_raw = None
        if lf and rf:
            w_raw = rf["a"] - lf["a"]
            if 2.4 / scale <= w_raw <= 4.8 / scale or (cam.auto_scale and len(self.widths) < 20 and 1.0 < w_raw < 12):
                # joint fit, shared heading and curvature
                rows, ys, ws = [], [], []
                for side, f in ((0, lf), (1, rf)):
                    for zz, xx, ww in zip(f["z"], f["x"], f["w"], strict=True):
                        rows.append([1.0 - side, float(side), zz, zz * zz])
                        ys.append(xx)
                        ws.append(ww)
                design = np.array(rows) * np.array(ws)[:, None]
                sol, *_ = np.linalg.lstsq(design, np.array(ys) * np.array(ws), rcond=None)
                cl, cr, b, c = (float(s) for s in sol)
                width_raw = cr - cl
                if width_raw > 0:
                    self.widths.append(width_raw)
                    left_m, right_m = -cl, cr
            else:
                # keep the better-supported one
                if lf["n"] >= rf["n"]:
                    rf = None
                else:
                    lf = None
        if left_m is None:
            w_known = (float(np.median(self.widths[-600:])) if self.widths else 3.5 / scale)
            if lf:
                left_m, right_m, b, c = -lf["a"], w_known + lf["a"], lf["b"], lf["c"]
            elif rf:
                right_m, left_m, b, c = rf["a"], w_known - rf["a"], rf["b"], rf["c"]
        conf = 0.0
        if lf and rf and left_m is not None:
            conf = min(conf_side["left"], conf_side["right"])
        elif lf or rf:
            conf = 0.6 * max(conf_side.values())
        lines_img = [(n, f["uv"]) for n, f in (("left", lf), ("right", rf)) if f]
        return LaneGeometry(
            t=t,
            left_m=None if left_m is None else left_m * scale,
            right_m=None if right_m is None else right_m * scale,
            confidence=round(conf, 3),
            left_marked=lf is not None,
            right_marked=rf is not None,
            left_dashed=None if lf is None or luma is None else bool(lf["cov"] < 0.7),
            right_dashed=None if rf is None or luma is None else bool(rf["cov"] < 0.7),
            b=b, c=c, horizon_y=vh, scale=scale, width_raw=width_raw, lines_img=lines_img,
        )

    def _update_horizon(self, luv, ruv) -> None:
        def line(uv):
            uv = np.array(uv)
            near = uv[uv[:, 1] > np.median(uv[:, 1])] if len(uv) >= 8 else uv
            if len(near) < 3 or np.ptp(near[:, 1]) < 5:
                return None
            k, a = np.polyfit(near[:, 1], near[:, 0], 1)  # u = a + k v
            return k, a
        lk, rk = line(luv), line(ruv)
        if not lk or not rk or abs(lk[0] - rk[0]) < 0.2:
            return
        v = (rk[1] - lk[1]) / (lk[0] - rk[0])
        frame_v_min, frame_v_max = 0.2 * self.cam.height, 0.8 * self.cam.height
        if not frame_v_min < v < frame_v_max:
            return
        self.vps.append(v)
        self.vps = self.vps[-200:]
        if len(self.vps) >= 5:
            med = float(np.median(self.vps))
            # back to band rows
            self.horizon_band = (med - self.cam.band_top) * 360 / self.cam.band_h
