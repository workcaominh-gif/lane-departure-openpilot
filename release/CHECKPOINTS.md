# Checkpoints

This project trains nothing. The lane model is the published TwinLiteNet+ network with its BDD100K weights; the
departure rule (`edge/ldw/departure.py`) has no weights. Nothing is released here.

| Item | Local source | Size | sha256 | Format | What it is | Publishable |
|---|---|---|---|---|---|---|
| TwinLiteNet+ Small | `twinlitenetplus_small.pth` in the author's app checkout (not in this repo) | 594,777 bytes | `0dd3bd7356a5b70e1d21ae60cd09b55641b48bde738393177f94daff17ab6360` | PyTorch state dict | Third-party pretrained lane + drivable-area segmentation weights (Small size, about 121,552 parameters) | Not redistributed: get the code and weights from https://github.com/chequanghuy/TwinLiteNetPlus (MIT) |

The ONNX export used in the evaluation (`twinlite_small_lane.onnx`, 526,889 bytes) was on an external drive that is not
mounted; it is rebuilt from the `.pth` with `edge/ldw/run.sh export`. Its sha256 was not recorded.
