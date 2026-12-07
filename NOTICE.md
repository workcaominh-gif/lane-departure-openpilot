# Third-party work and data

| Item | Licence | Use here |
|---|---|---|
| TwinLiteNet+ (Che et al.), https://github.com/chequanghuy/TwinLiteNetPlus | MIT | lane segmentation network and BDD100K weights; run by `edge/ldw/run_video.py` from a separate checkout, not copied here |
| comma2k19 (comma.ai), https://github.com/commaai/comma2k19 | MIT | 34 one-minute segments (CAN speed, turn-signal lever, video) for scoring; 7 short demo clips with a lane overlay in `media/` |
| openpilot (comma.ai), https://github.com/commaai/openpilot | MIT | its driving model's lane lines and path are used in the phone app described in `docs/`; no openpilot code is in this repo |
| BDD100K (Yu et al.) | BDD100K licence (non-commercial research) | training data of the TwinLiteNet+ weights |
| Vietnamese dashcam drives (57 min) | third-party public videos | only the aggregate counts and per-warning verdicts are published; no footage, frames, links or channel names |
