"""Score the lane departure decision on the lane-geometry runs (standard library only; no model, no Docker).

  python3 -m edge.ldw.evaluate [--ldw-dir "data/ldw"] [--out results]

comma2k19 (ground truth from the car's CAN bus, edge/ldw/comma_can.py): speed, and the turn-signal lever. Every
signalled lane change crosses a line, so each turn-signal interval (plus 2 s before, 6 s after) is a true crossing
toward that side. Scores:
  crossing detection  share of signalled lane changes where the decision *without* lane-change suppression and
                      without the turn signal warned toward the signalled side (the geometry and timing work);
  lane-change silence share of them the default decision (phone: no turn signal) kept silent by its heuristic;
  warnings per hour   default decision, outside every signal window, per hour driven at or above the minimum speed.
                      Not all are false: drivers also change lanes without signalling. A sample is checked by eye
                      (ldw_handcheck.json).
Vietnamese drives (no speed, no turn signal): the speed gate is switched off, so every warning counts; per hour of
video. Written: <out>/ldw_results.json, <out>/ldw_results.md, <ldw-dir>/warnings_{comma,vn}.json (for frame checks).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

from edge.ldw.comma_can import segment_truth, speed_at
from edge.ldw.departure import DepartureDetector, LaneFrame, LdwConfig

PRE_S, POST_S = 2.0, 6.0
# The first configuration, fixed before any comma2k19 run; the defaults of LdwConfig were then tuned on the
# "tune" half (even segment numbers) and are reported on the "holdout" half (odd numbers) too.
INITIAL = {"smoothing": 1.0, "earliest_margin_m": 0.75, "min_out_speed_mps": 0.1, "persist_s": 0.2,
           "lane_change_speed_mps": 0.6}


def load_run(path: Path) -> tuple[dict, list[dict]]:
    meta, rows = {}, []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        if "meta" in d:
            meta = d["meta"]
        else:
            rows.append(d)
    return meta, rows


def frames(rows: list[dict]):
    for r in rows:
        yield LaneFrame(r["t"], r["left_m"], r["right_m"], r["confidence"], r["left_marked"], r["right_marked"],
                        r["left_dashed"], r["right_dashed"])


def run(rows, cfg: LdwConfig, speed=None, indicator=None):
    """Returns (warning onsets [(t, side, offset, v, tlc)], lane switches [t], frames above speed, suppress counts)."""
    det = DepartureDetector(cfg)
    onsets, switches, above, supp = [], [], 0, {}
    last_sw = 0
    for f in frames(rows):
        sp = speed(f.t) if speed else None
        ind = indicator(f.t) if indicator else None
        d = det.update(f, sp, ind)
        if det.lane_switches != last_sw:
            switches.append(f.t)
            last_sw = det.lane_switches
        if sp is None or sp >= cfg.min_speed_kmh:
            above += 1
        for k, why in d.suppressed.items():
            if k in ("left", "right"):
                supp[why] = supp.get(why, 0) + 1
        if d.onset:
            s = d.warning
            onsets.append((round(f.t, 2), s, round(d.offset_m, 3), round(d.lateral_speed_mps or 0, 3),
                           None if d.tlc_s.get(s) is None else round(d.tlc_s[s], 2)))
    return onsets, switches, above, supp


def comma(ldw_dir: Path, cfg: LdwConfig, subset: str = "all") -> tuple[dict, list]:
    """subset: all, tune or holdout (fixed by the segment number: even = tune, odd = holdout)."""
    raw_cfg = replace(cfg, lane_change_speed_mps=math.inf)
    runs = sorted((ldw_dir / "runs/comma").glob("*.jsonl"))
    runs = [r for r in runs if Path(str(r) + ".done").exists()]
    if subset != "all":
        runs = [r for r in runs if (int(r.stem.rsplit("__", 1)[1]) % 2 == 0) == (subset == "tune")]
    tot = {"segments": 0, "frames": 0, "hours_above_min_speed": 0.0, "signalled_lane_changes": 0,
           "detected_raw": 0, "silenced_default": 0, "tracker_switch_in_window": 0,
           "warnings_outside_windows": 0, "warnings_in_windows_default": 0, "warnings_with_indicator_input": 0,
           "suppressed_frames": {}}
    warn_list = []
    for p in runs:
        if not Path(str(p) + ".done").exists():
            continue
        seg = ldw_dir / "comma2k19" / p.stem
        truth = segment_truth(seg)
        meta, rows = load_run(p)
        if not rows:
            continue
        fps = meta.get("fps", 10)

        def speed(t, sp=truth["speed"]):
            return speed_at(sp, t)

        def indicator(t, bl=truth["blinks"]):
            for a, b, s in bl:
                if a <= t <= b:
                    return s
            return "off"

        windows = [(a - PRE_S, b + POST_S, s) for a, b, s in truth["blinks"]]
        # only lane changes driven at speed (the warning's operating range)
        lane_changes = [(a, b, s) for a, b, s in windows if (speed((a + b) / 2) or 0) >= cfg.min_speed_kmh]
        on_raw, _, _, _ = run(rows, raw_cfg, speed)
        on_def, sw, above, supp = run(rows, cfg, speed)
        on_ind, _, _, _ = run(rows, cfg, speed, indicator)
        tot["segments"] += 1
        tot["frames"] += len(rows)
        tot["hours_above_min_speed"] += above / fps / 3600
        for k, v in supp.items():
            tot["suppressed_frames"][k] = tot["suppressed_frames"].get(k, 0) + v
        for a, b, s in lane_changes:
            tot["signalled_lane_changes"] += 1
            if any(a <= t <= b and side == s for t, side, *_ in on_raw):
                tot["detected_raw"] += 1
            if not any(a <= t <= b and side == s for t, side, *_ in on_def):
                tot["silenced_default"] += 1
            if any(a <= t <= b for t in sw):
                tot["tracker_switch_in_window"] += 1

        def inside(t, ws=windows):
            return any(a <= t <= b for a, b, _ in ws)

        for o in on_def:
            if inside(o[0]):
                tot["warnings_in_windows_default"] += 1
            else:
                tot["warnings_outside_windows"] += 1
                warn_list.append({"segment": p.stem, "t": o[0], "side": o[1], "offset_m": o[2], "v_mps": o[3],
                                  "tlc_s": o[4], "speed_kmh": round(speed(o[0]) or 0, 1)})
        tot["warnings_with_indicator_input"] += sum(1 for o in on_ind if not inside(o[0]))
    h = tot["hours_above_min_speed"]
    n = tot["signalled_lane_changes"]
    tot["crossing_detection_rate"] = round(tot["detected_raw"] / n, 3) if n else None
    tot["lane_change_silenced_rate"] = round(tot["silenced_default"] / n, 3) if n else None
    tot["tracker_switch_rate"] = round(tot["tracker_switch_in_window"] / n, 3) if n else None
    tot["warnings_outside_per_hour"] = round(tot["warnings_outside_windows"] / h, 1) if h else None
    tot["hours_above_min_speed"] = round(h, 3)
    return tot, warn_list


def vn(ldw_dir: Path, cfg: LdwConfig) -> tuple[dict, list]:
    cfg = replace(cfg, require_speed=False, min_speed_kmh=0.0)
    out, warn_list = {}, []
    for p in sorted((ldw_dir / "runs/vn").glob("*.jsonl")):
        if not Path(str(p) + ".done").exists():
            continue
        meta, rows = load_run(p)
        if not rows:
            continue
        on, sw, _, supp = run(rows, cfg)
        hours = len(rows) / meta.get("fps", 5) / 3600
        lane_frames = sum(1 for r in rows if r["confidence"] >= cfg.min_confidence and r["left_m"] is not None)
        out[p.stem] = {"minutes": round(hours * 60, 1), "warnings": len(on), "per_hour": round(len(on) / hours, 1),
                       "lane_switches": len(sw), "lane_found_share": round(lane_frames / len(rows), 3),
                       "suppressed_frames": supp}
        for o in on:
            warn_list.append({"video": p.stem, "t": o[0], "side": o[1], "offset_m": o[2], "v_mps": o[3], "tlc_s": o[4]})
    hours = sum(v["minutes"] for v in out.values()) / 60
    total = {"hours": round(hours, 3), "warnings": sum(v["warnings"] for v in out.values())}
    total["per_hour"] = round(total["warnings"] / hours, 1) if hours else None
    return {"per_video": out, "total": total}, warn_list


def markdown(res: dict, handcheck: Path) -> str:
    def table(rows, head):
        return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                         + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])

    rows = [[k, v["segments"], round(v["hours_above_min_speed"] * 60, 1), v["signalled_lane_changes"],
             v["crossing_detection_rate"], v["lane_change_silenced_rate"], v["warnings_outside_windows"],
             v["warnings_outside_per_hour"]] for k, v in res["comma2k19_variants"].items()]
    vn = res["vietnam"]
    vrows = [[k, v["minutes"], v["lane_found_share"], v["warnings"], v["per_hour"], v["lane_switches"]]
             for k, v in vn["per_video"].items()]
    hc = json.loads(handcheck.read_text()) if handcheck.exists() else {}
    out = [
        "# Lane departure warning: measured results",
        "",
        "Generated by `python3 -m edge.ldw.evaluate` (see edge/ldw/README.md). TwinLiteNet+ Small lane model,",
        "the reference geometry of edge/ldw/lanes.py, the decision of edge/ldw/departure.py.",
        "",
        "## comma2k19 (US highway, CAN speed and turn-signal lever as ground truth)",
        "",
        "34 one-minute segments of chunk 1, 10 frames/s; minutes counted at or above 60 km/h. A signalled lane change",
        "is a true line crossing (window: 2 s before the lever to 6 s after). *Crossing detection*: the decision with the",
        "lane-change heuristic off warned toward that side in the window. *Silenced*: the phone configuration (no turn",
        "signal) kept quiet. *Outside*: warnings outside every signal window. `initial` = the configuration fixed",
        "before any run; `tuned` = the defaults, tuned on the even-numbered segments (`tune`) and also reported on",
        "the odd ones (`holdout`).",
        "",
        table(rows, ["config / segments", "n", "minutes >= 60 km/h", "signalled lane changes", "crossing detection",
                     "silenced", "warnings outside", "outside per hour"]),
        "",
    ]
    if hc:
        t = hc.get("comma2k19_tuned_outside_signal_windows", {})
        i = hc.get("comma2k19_initial_config_sample", {})
        out += [f"Hand check (tuned, all {t.get('checked')} warnings outside the windows): {t.get('drift')} real drifts,",
                f"{t.get('lane_change')} unsignalled lane changes, {t.get('false')} false. Initial configuration, {i.get('checked')}",
                f"of {i.get('of')}: {i.get('drift_or_lane_change')} drifts or lane changes, {i.get('false')} false.", ""]
    out += [
        "## Vietnamese drives (third-party dashcam videos, not redistributed; no speed, no turn signal: speed gate off)",
        "",
        "First 10 minutes of each long drive and the 17 one-minute clips, 5 frames/s, tuned configuration.",
        "",
        table(vrows, ["video", "minutes", "lane found", "warnings", "per hour", "lane switches"]),
        "",
        f"Total: {vn['total']['warnings']} warnings in {round(vn['total']['hours'] * 60, 1)} min = {vn['total']['per_hour']} per hour.",
    ]
    v = hc.get("vietnam_sample")
    if v:
        out += ["", f"Hand check of {v['checked']} of {v['of']}: {v['drift']} drifts, {v['lane_change']} lane changes, "
                    f"{v['false']} false. {v.get('notes', '')}"]
    return "\n".join(out) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ldw-dir", type=Path, default=Path("data/ldw"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--set", action="append", default=[], help="config override key=value (repeatable)")
    ap.add_argument("--subset", default="all", choices=["all", "tune", "holdout"])
    ap.add_argument("--quick", action="store_true", help="print the comma2k19 scores only, write nothing")
    a = ap.parse_args(argv)
    cfg = LdwConfig(**{k: float(v) for k, v in (kv.split("=") for kv in a.set)})
    if a.quick:
        print(json.dumps(comma(a.ldw_dir, cfg, a.subset)[0]))
        return
    c, cw = comma(a.ldw_dir, cfg, a.subset)
    keys = ("segments", "hours_above_min_speed", "signalled_lane_changes", "crossing_detection_rate",
            "lane_change_silenced_rate", "tracker_switch_rate", "warnings_outside_windows", "warnings_outside_per_hour")
    variants = {}
    for name, conf in (("initial", replace(cfg, **INITIAL)), ("tuned (default)", cfg)):
        for sub in ("tune", "holdout", "all"):
            r = comma(a.ldw_dir, conf, sub)[0]
            variants[f"{name} / {sub}"] = {k: r[k] for k in keys}
    v, vw = vn(a.ldw_dir, cfg)
    (a.ldw_dir / "warnings_comma.json").write_text(json.dumps(cw, indent=0))
    (a.ldw_dir / "warnings_vn.json").write_text(json.dumps(vw, indent=0))
    res = {"config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}, "initial_config": INITIAL,
           "comma2k19": c, "comma2k19_variants": variants, "vietnam": v,
           "windows_s": {"before_signal": PRE_S, "after_signal": POST_S}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ldw_results.json").write_text(json.dumps(res, indent=1))
    (a.out / "ldw_results.md").write_text(markdown(res, a.out / "ldw_handcheck.json"))
    print(json.dumps({"comma2k19": c, "vietnam_total": v["total"]}, indent=1))


if __name__ == "__main__":
    main()
