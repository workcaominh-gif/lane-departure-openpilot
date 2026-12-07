# edge/ldw: lane departure warning

Lane geometry in, lane-departure warnings out (`LdwEvent` for edge/alerts). The system only
warns: nothing here steers or brakes.

| File | Role | Runs where |
|---|---|---|
| `departure.py` | **the decision**: per-frame lane geometry + speed -> warning, with hysteresis, gates, lane-change heuristic | anywhere, standard library only; port line by line to Swift / Kotlin |
| `lanes.py` | lane geometry from TwinLiteNet+'s lane mask (tracks, flat-road back-projection, joint fit, dashed/solid) | Docker (numpy) |
| `run_video.py`, `export_onnx.py` | TwinLiteNet+ (the apps' lane model) on a video -> per-frame geometry JSONL | Docker (onnxruntime) |
| `comma_can.py`, `fetch_comma2k19.py` | comma2k19 ground truth (CAN speed, turn-signal lever) and range-request download of single files | standard library |
| `evaluate.py`, `handcheck.py` | scores; frame strips for checking warnings by eye | standard library + host ffmpeg |
| `demo.py` | demo moments with lane overlay (Docker / host ffmpeg) | Docker |
| `run.sh`, `Dockerfile` | one-command reruns; image `ldw-perception` | host |

## The decision (`departure.py`)

Input per frame (`LaneFrame`): distance from the car's centreline to the left and right lane lines at the car, in
metres (or `LaneFrame.from_centre_fit(c0, width)` from the apps' `LaneModel` centre fit x = c0 + b·z + c·z²), lane
confidence, whether each line was really seen this frame (`*_marked`; a side placed one lane width from the other
line is not marked), dashed/solid if known; plus speed and, when the car reports it, the turn signal.

1. Offset and width are averaged over frames (`smoothing` 0.4), lateral speed is the least-squares slope of the offset over
   `velocity_window_s`.
2. Per side: margin = distance to the line minus half the car's width; TLC = margin / outward speed.
3. A side triggers when the car moves outward at >= 0.2 m/s and either TLC <= 1 s inside the earliest warning line
   (`earliest_margin_m` 0.5 m; ISO 17361 allows up to 0.75 m) or the wheel is already on the line. It must hold
   `persist_s` (0.4 s).
4. Hysteresis: the warning ends when the car moves back or is clearly away; the side re-arms only after 1 s at least
   0.3 m inside, so riding the line gives one warning, not many.
5. Gates: speed below 60 km/h (UN R130's operating range) or unknown; confidence below 0.5; the line on that side not
   seen in the last 0.5 s; turn signal toward that side; the tracker just switched lanes; lane width outside 2.4-4.8 m.

**Deliberate lane change without a turn signal (heuristic).** Phones do not see the indicator. A lane change is a
brisk, committed lateral move; an unintended drift is slow. When a side triggers with outward speed >=
`lane_change_speed_mps` (0.45 m/s) over a dashed line or one of unknown type, the move is taken as a lane change and
that side stays quiet for 4 s or until the tracker reports the new lane. A solid line is never taken as a lane
change. It fails on: fast unintended drifts (dozing on a curve, a swerve: silenced), slow lane changes and merges
(warned), and whenever the dashed/solid read is wrong (the lane head bridges dash gaps; dashes are read from the
paint brightness along the line, which fails at night and in rain).

When the turn signal is unknown, the event carries `indicator_unknown=True`; edge/alerts then needs 0.2 m more offset.

## Rerun

```bash
edge/ldw/run.sh export                  # once: TwinLiteNet+ .pth (TwinLiteNet+ checkout, mounted read-only) -> ONNX
python3 -m edge.ldw.fetch_comma2k19 can --chunk 1 --out data/ldw/comma2k19   # CAN logs
python3 -m edge.ldw.fetch_comma2k19 video --chunk 1 --out ... SEGMENT ...   # videos of the evaluation segments
edge/ldw/run.sh comma                   # lane geometry for the segments in comma_eval_segments.txt (~2.5 min each)
edge/ldw/run.sh vn                      # Vietnamese drives (first 10 min of each, LDW_VN_MAX_S)
python3 -m edge.ldw.evaluate            # scores -> eval/results/edge/ldw_results.json
pytest -q tests/test_ldw.py
```

Results: [results/ldw_results.md](../results/ldw_results.md). In short (tuned defaults,
TwinLiteNet+ Small): on 34 comma2k19 segments (32.8 min at >= 60 km/h, 32 signalled lane changes) the crossing was
detected in 81 % of lane changes (69 % on the held-out half), the no-indicator heuristic kept 84 % of them silent, and
there were 7.3 warnings per hour outside any signal window (4 warnings; by eye 2 real drifts, 2 false). The
untuned first configuration gave 47.5 per hour. Vietnamese drives (57 min, speed gate off): 14.7 per hour; by eye
2 drifts, 5 lane changes, 7 false.

## Limits

- The geometry is simpler than the apps' (no horizon search, no BEV world model, no road-edge fallback); it is the
  reference for the decision, not a copy of LaneFusion. Lateral metres need the camera height and horizon: known for
  comma2k19 (EON, 1.22 m, f = 910 px), guessed for public dashcam videos (lateral scale set so the median lane is 3.5 m).
- comma2k19 is US highway driving; its ground truth for crossings is the turn-signal lever, so unsignalled lane
  changes count as warnings "outside" and are separated only by the hand check.
- The Vietnamese drives have no speed: their warning rates are with the speed gate off.
