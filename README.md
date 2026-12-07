# lane-departure-openpilot

A lane-departure warning (LDW) rule that works from lane geometry only, plus the scoring tools and notes around it. The lane lines come from TwinLiteNet+ (a small segmentation network); the same decision rule is meant to take the lane lines and path of the openpilot driving model on a phone, and `docs/` describes that phone integration. The rule is checked on comma2k19 (US highway, turn-signal lever as ground truth) and on 57 minutes of Vietnamese dashcam driving by hand. On comma2k19 it catches 81% of signalled lane crossings with 7.3 other warnings per hour. It only warns; nothing steers or brakes.

## Demo

<!-- inline-videos -->
These play right here on GitHub (smaller copies; the full-quality files are in `media/`).

**drift left** ([full-quality file](media/bench-drift-left.mp4))

https://github.com/user-attachments/assets/47ce1f50-6037-4c6b-8922-acd3e1b3ed5f

**second drift** ([full-quality file](media/bench-drift-left-2.mp4))

https://github.com/user-attachments/assets/c83877fd-5383-42b1-a776-2308d65b36f2

**signalled lane change** ([full-quality file](media/bench-lane-change-silenced.mp4))

https://github.com/user-attachments/assets/31365d7f-3dd9-420a-9297-daafbbc448fe

**slow lane change** ([full-quality file](media/bench-lane-change-slow.mp4))

https://github.com/user-attachments/assets/c0fe4c3b-b61b-4a67-a03b-7c95a9bb4556

**late turn signal** ([full-quality file](media/bench-late-signal.mp4))

https://github.com/user-attachments/assets/e0f349f1-8600-4631-a952-9cd3563a09b6

**night** ([full-quality file](media/bench-night.mp4))

https://github.com/user-attachments/assets/f5847985-63fa-41af-a9fa-1c9910275cab

**rain at night** ([full-quality file](media/bench-rain-night.mp4))

https://github.com/user-attachments/assets/d9aa28ad-9e86-49e1-88bc-805c71e615cc


Seven 12-second comma2k19 clips with the rule running are in `media/`: [drift left](media/bench-drift-left.mp4), [second drift](media/bench-drift-left-2.mp4), [signalled lane change](media/bench-lane-change-silenced.mp4), [slow lane change](media/bench-lane-change-slow.mp4), [late turn signal](media/bench-late-signal.mp4), [night](media/bench-night.mp4), [rain at night](media/bench-rain-night.mp4). The Vietnamese drives are third-party videos and are not included.

## Results

comma2k19, 34 one-minute segments (32.8 min at 60 km/h or more, 32 signalled lane changes), TwinLiteNet+ Small, 10 frames/s. The defaults were tuned on the even-numbered segments and also scored on the odd ones.[^1]

| Configuration | Crossings detected | Silenced without turn signal | Warnings outside signal windows | Per hour |
|---|---|---|---|---|
| First configuration (before any run), all 34 | 0.875 | 0.688 | 26 | 47.5 |
| Tuned defaults, tune half (17) | 0.938 | 0.812 | 2 | 7.2 |
| Tuned defaults, holdout half (17) | 0.688 | 0.875 | 2 | 7.4 |
| Tuned defaults, all 34 | 0.812 | 0.844 | 4 | 7.3 |

Hand check of the 4 tuned warnings outside signal windows: 2 real drifts, 2 false (rain/glare at night, symmetric lines at night).[^2] Of 12 hand-checked warnings of the first configuration, 3 were real and 9 false.

Vietnamese dashcam drives, 57.0 min in total (four 10-minute drives and 17 one-minute clips), no speed and no turn signal so the speed gate is off, tuned configuration: 14 warnings (14.7 per hour). Hand-checked: 2 drifts, 5 lane changes, 7 false.[^3] The 5 lane changes are expected warnings without a turn signal. Two of the false warnings were in a stop-and-go queue that a 60 km/h gate would silence with GPS speed (not measured with GPS).

There is no baseline such as a commercial LDW system in this repo; the only comparison is first configuration against tuned. Compared with a camera-free or other open LDW: not measured.

## What worked and what failed

Worked:
- A short decision rule (smoothing, time-to-line-crossing, hysteresis, gates) that is simple enough to port line by line to Swift and Kotlin.
- Cutting false warnings from 47.5 to 7.3 per hour by smoothing and a 0.4 s persistence requirement; the first configuration warned on frame-to-frame jitter of the fitted lines.

Failed or weak:
- Held-out crossing detection is 0.688, against 0.938 on the tuning half. With 16 lane changes per half, one lane change moves it by 6 points; the gap may be partly noise but the tuned figure is optimistic.
- The no-indicator lane-change heuristic (a quick move over a dashed line is a lane change) fails on fast unintended drifts, slow lane changes, and wherever the dashed/solid read is wrong, which happens at night and in rain.
- In Vietnam the lane was found in only 5 to 97% of frames depending on the clip (for example a garage clip 5%, a junction clip 11%); lateral metres there are a guess because the camera is unknown (lane width assumed 3.5 m).
- Of 14 Vietnamese warnings, 7 were false. The rate (14.7 per hour) is with the speed gate off, so it is not what a driver would see with GPS speed.

## How it works

```mermaid
flowchart LR
  V[video frame] --> T[TwinLiteNet+ lane mask]
  T --> G[lanes.py: lane tracks, flat-road geometry, offset and width]
  G --> D[departure.py: smoothing, time to line crossing, hysteresis, gates]
  S[speed, turn signal if known] --> D
  D --> E[LdwEvent: left or right]
```

Details of each gate and parameter are in `docs/ldw_design.md`. The phone app uses the openpilot model's lane lines and path in place of the TwinLiteNet+ mask where the openpilot switch is on; notes on that, and on the lead-car ribbon built on the same path, are in `docs/lead_and_lanes_notes.md` and `docs/op_ribbon_lead_notes.md`. Those notes record the design; no distance or timing numbers for them were measured (not measured), and the on-phone behaviour is unverified.

## How to run

The decision rule and its tests need only Python 3 and pytest:

```bash
pip install pytest==9.2.0
scripts/run_tests.sh                 # 12 tests, synthetic lane geometry; prints "12 passed"
```

Checked on 7 December 2026 in a clean shell (Python 3.11): 12 passed in under a second, and `python3 -m edge.ldw.evaluate --help` and `python3 -m edge.ldw.fetch_comma2k19 --help` start. The full evaluation below was not re-run (see the note after it).

The full evaluation needs Docker, ffmpeg, a TwinLiteNet+ checkout with weights (see `release/CHECKPOINTS.md`) and the comma2k19 files:

```bash
export LANE_ROOT=/path/to/checkout-with-vendor-twinlitenetplus-and-export-pth
edge/ldw/run.sh export                                           # .pth -> ONNX
python3 -m edge.ldw.fetch_comma2k19 can --chunk 1 --out data/ldw/comma2k19
python3 -m edge.ldw.fetch_comma2k19 video --chunk 1 --out data/ldw/comma2k19 SEGMENT ...
edge/ldw/run.sh comma                                            # lane geometry per segment
python3 -m edge.ldw.evaluate                                     # scores
```

`edge/ldw/run.sh comma` reads the segment list from `data/ldw/comma_eval_segments.txt` (not included; the 34 segments are named in `results/ldw_results.json`). The scores in `results/` were produced with an earlier copy of these scripts on a drive that is not mounted now, so I did not re-run the full evaluation for this release (unverified reproduction).

## Checkpoints

None of our own: this project trains nothing, so the GitHub Release [v1.0](https://github.com/workcaominh-gif/lane-departure-openpilot/releases/tag/v1.0) has no weight assets. The lane network is TwinLiteNet+ with its published BDD100K weights (see `release/CHECKPOINTS.md`).

## Data and licences

comma2k19 (MIT) and openpilot (MIT) from comma.ai; TwinLiteNet+ (MIT) trained on BDD100K. Our code is MIT. See `NOTICE.md`.

## Limitations

- US highway ground truth only; Vietnamese results are by eye on 14 warnings, which is a small sample.
- Crossings are defined by the turn-signal lever, so unsignalled lane changes show up as "outside" warnings and are separated only by the hand check.
- The geometry is simpler than the phone apps' (no horizon search, no bird's-eye world model, no road-edge fallback). It is the reference for the decision rule, not a copy of the app.
- No real-phone result for lane departure is reported here.

## Citation

- Che, Q.-H., Le, D.-T., Pham, M.-Q., Nguyen, V.-T., Lam, D.-K. TwinLiteNetPlus: A Stronger Model for Real-time Drivable Area and Lane Segmentation. https://github.com/chequanghuy/TwinLiteNetPlus
- Schafer, H., Santana, E., Haden, A., Biasini, R. A Commute in Data: The comma2k19 Dataset. arXiv:1812.05752, 2018.
- comma.ai. openpilot. https://github.com/commaai/openpilot
- Yu, F. et al. BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning. CVPR 2020.

[^1]: `eval/results/edge/ldw_results.md`, `eval/results/edge/ldw_results.json` (copied to `results/`); `docs/STATUS.md` checkpoint 5.
[^2]: `eval/results/edge/ldw_handcheck.json` (copied to `results/`).
[^3]: `eval/results/edge/ldw_results.md` section "Vietnamese drives" and `eval/results/edge/ldw_handcheck.json`.
