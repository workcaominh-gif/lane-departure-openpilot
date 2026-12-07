"""Export TwinLiteNet+ (lane head only, softmax inside) to ONNX for the video reference. Runs inside Docker.

  python -m edge.ldw.export_onnx --out-dir /data/ldw/models      # writes twinlite_{nano,small,medium}_lane.onnx

Input `image` float32 1x3x384x640 RGB 0..1 (the apps' canvas), output `lane` 1x384x640 probability of lane line.
onnxruntime is used for the runs because PyTorch eager ran this network 3x slower on the arm64 CPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from edge.ldw.run_video import load_model


class LaneOnly(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        _, lane = self.net(image)
        return torch.softmax(lane, 1)[:, 1]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lane-root", type=Path, default=Path("/lane"))
    a = ap.parse_args(argv)
    import onnxruntime as ort

    a.out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for size in ("nano", "small", "medium"):
        net = LaneOnly(load_model(a.lane_root, size)).eval()
        x = torch.rand(1, 3, 384, 640)
        out = a.out_dir / f"twinlite_{size}_lane.onnx"
        torch.onnx.export(net, x, str(out), opset_version=17, input_names=["image"], output_names=["lane"])
        ref = net(x).detach().numpy()
        got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
        report[size] = {"bytes": out.stat().st_size, "max_abs_diff_vs_pytorch": float(np.abs(ref - got).max()),
                        "parameters": sum(p.numel() for p in net.parameters())}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
