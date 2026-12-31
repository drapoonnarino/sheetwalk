"""Ink readers. Optional: the surface is a plain tifxyz, any reader works on it.

`v5`   Reader V5 by Domenico Russo (pip install git+https://github.com/DomRusso2/reader-v5, weights CC BY-NC 4.0).
       On a processor it runs through OpenVINO when that is installed, about twice as fast with the same result.
`hecate` The Vesuvius Challenge team's reader Hecate, 9.6 um version (huggingface.co/scrollprize/hecate, MIT). A second
       opinion: another network, trained by other people. Best on the 9.6 um level of a 2.4 um scan.
`flat` Reader V3, Reader V4 and the team's ink_9um checkpoints, through the model code of villa (set VILLA to a clone).
"""
from __future__ import annotations

import os
import sys

import numpy as np


def tiles(stack, M, f, size: int = 384, stride: int = 272):
    """Weighted mean of f(tile, mask) over the page."""
    _, H, W = stack.shape
    ph, pw = max(0, size - H), max(0, size - W)
    s = np.pad(stack, ((0, 0), (0, ph), (0, pw)), mode="reflect") if ph or pw else stack
    m = np.pad(M, ((0, ph), (0, pw)))
    h, w = m.shape
    total, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    u = np.hanning(size + 2)[1:-1].astype(np.float32) ** 0.7
    u = u[:, None] * u[None] + 1e-4
    for y in sorted({*range(0, h - size + 1, stride), h - size}):
        for x in sorted({*range(0, w - size + 1, stride), w - size}):
            at = np.s_[y : y + size, x : x + size]
            if m[at].mean() >= 0.12:
                total[at] += f(s[(slice(None), *at)], m[at]) * u
                weight[at] += u
    return (total / np.maximum(weight, 1e-6))[:H, :W]


class V5:
    def __init__(self, checkpoint: str, device: str | None = None):
        import torch
        import reader_v5.infer as infer
        import reader_v5.network as net
        self.torch, self.infer = torch, infer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.engine = net.load_reader(checkpoint, self.device), None
        if self.device == "cpu":
            try:
                self._openvino(net, checkpoint)
            except ImportError:
                pass

    def _openvino(self, net, checkpoint):
        import openvino as ov
        torch = self.torch

        def forward(s, x):
            """The auto-focus with its depth interpolation written out (the network only moves layers up and down)."""
            dz, side = s.offset_and_side(x)
            d = x.shape[2]
            i = (s.z_out.view(1, -1, 1, 1) + dz.float() + 0.5 * (d - 1)).clamp(0, d - 1)
            lo = torch.floor(i).clamp(0, d - 2)
            f, lo = (i - lo).unsqueeze(1), lo.long().unsqueeze(1)
            return torch.gather(x.float(), 2, lo) * (1 - f) + torch.gather(x.float(), 2, lo + 1) * f, dz, side

        net.AutoFocus.forward = forward

        class Ink(torch.nn.Module):
            def __init__(s, m):
                super().__init__()
                s.m = m

            def forward(s, x):
                return s.m(x)[0]

        path, core = os.path.splitext(checkpoint)[0] + ".openvino.xml", ov.Core()
        if not os.path.exists(path):
            ov.save_model(ov.convert_model(torch.export.export(Ink(self.model).eval(), (torch.zeros(1, 1, 21, 384, 384),))), path, compress_to_fp16=False)
        self.engine = core.compile_model(path, "CPU", {"INFERENCE_PRECISION_HINT": "bf16" if "amx_bf16" in _cpu() else "f32", "PERFORMANCE_HINT": "LATENCY"})

    def _tile(self, x, _):
        x = self.infer.normalise(x)[None, None]
        if self.engine is not None:
            return 1 / (1 + np.exp(-self.engine(x)[0][0, 0]))
        torch = self.torch
        with torch.inference_mode(), self.infer._amp(self.device):
            return torch.sigmoid(self.model(torch.from_numpy(x).to(self.device))[0].float())[0, 0].cpu().numpy()

    def side(self, stack, M, n: int = 25) -> tuple[float, float]:
        """How much the layers look like the written side facing up: (as they are, reversed)."""
        torch, s = self.torch, self.infer.centre_layers(stack)
        H, W = M.shape
        k, score = int(n ** 0.5), []
        for y in np.linspace(0, max(H - 384, 0), k).astype(int):
            for x in np.linspace(0, max(W - 384, 0), k).astype(int):
                if M[y : y + 384, x : x + 384].mean() > 0.6:
                    t = s[:, y : y + 384, x : x + 384]
                    if t.shape[1:] != (384, 384):
                        t = np.pad(t, ((0, 0), (0, 384 - t.shape[1]), (0, 384 - t.shape[2])), mode="reflect")
                    with torch.inference_mode():
                        score.append([float(torch.sigmoid(self.model.side(torch.from_numpy(self.infer.normalise(t[::f]))[None, None].to(self.device)))) for f in (1, -1)])
        return tuple(np.mean(score, 0)) if score else (0.5, 0.5)

    def __call__(self, stack, M, stride: int = 272):
        return tiles(self.infer.centre_layers(stack), M, self._tile, stride=stride)


class Hecate:
    """`checkpoint` is hecate_9.6um.pth, with hecate.py from the same page next to it."""

    def __init__(self, checkpoint: str):
        import torch
        self.engine, path = None, os.path.splitext(checkpoint)[0] + ".openvino.xml"
        try:
            import openvino as ov
        except ImportError:
            ov = None
        if ov is None or not os.path.exists(path):
            sys.path.insert(0, os.path.dirname(os.path.abspath(checkpoint)))
            from hecate import load_model

            class Ink(torch.nn.Module):
                def __init__(s):
                    super().__init__()
                    s.m = load_model(checkpoint)

                def forward(s, x):
                    f, ink = s.m.features_logits(x)
                    a = s.m.canonical.decoder.depth_collapse.attn_conv(f).float()
                    h = a.shape[2] // 2
                    a = a + s.m.depth_coordinate_scale * ((torch.arange(a.shape[2], dtype=torch.float32) - h) / h).view(1, 1, -1, 1, 1)
                    return torch.nn.functional.interpolate((a.softmax(2) * ink).sum(2).sigmoid(), size=x.shape[-2:], mode="bilinear", align_corners=False)

            self.torch, self.model = torch, Ink().eval()
            if ov is not None:
                ov.save_model(ov.convert_model(torch.export.export(self.model, (torch.rand(1, 1, 16, 64, 64),))), path, compress_to_fp16=False)
        if ov is not None:
            self.engine = ov.Core().compile_model(path, "CPU", {"INFERENCE_PRECISION_HINT": "bf16" if "amx_bf16" in _cpu() else "f32", "PERFORMANCE_HINT": "LATENCY"})
            self.model = None

    def _tile(self, x, _):
        x = x.astype(np.float32)[None, None] / 255
        if self.engine is not None:
            return self.engine(x)[0][0, 0]
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(x))[0, 0].numpy()

    def __call__(self, stack, M, stride: int = 48):
        c = stack.shape[0] // 2
        return tiles(stack[c - 8 : c + 8], M, self._tile, size=64, stride=stride)


class Flat:
    def __init__(self, *checkpoints: str, shift: int = 2):
        import torch
        sys.path.insert(0, os.path.join(os.environ.get("VILLA", "villa"), "vesuvius/src"))
        from vesuvius.ink_detection.config import InkConfig
        from vesuvius.ink_detection.models.model import make_model
        self.torch, self.shift, self.models = torch, shift, []
        for path in checkpoints:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            config = {k: v for k, v in saved["config"].items() if v is not None}
            if "terms" in (config.get("loss") or {}):   # only used in training
                config["loss"] = {"terms": [{k: v for k, v in t.items() if k != "target_channels"} for t in config["loss"]["terms"] if t["name"] != "BrierNNPULoss"]}
            model = make_model(InkConfig.from_mapping(config))
            model.load_state_dict(saved["model"])
            self.models.append(model.eval())

    def _tile(self, x, m):
        torch, x = self.torch, x.astype(np.float32)
        v = (x[:, m] if m.any() else x).ravel()[::7]
        lo, hi = np.percentile(v, [1, 99])
        v = np.clip(v, lo, hi)
        mid = np.median(v)
        x = (np.clip(x, lo, hi) - mid) / max(1.4826 * np.median(np.abs(v - mid)), 1e-6)
        x[:, ~m] = 0
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled="amx_bf16" in _cpu()):
            return np.mean([net(torch.from_numpy(x.astype(np.float32))[None, None])["ink"].float().sigmoid()[0, 0].numpy() for net in self.models], 0)

    def __call__(self, stack, M, stride: int = 272):
        c = stack.shape[0] // 2 + self.shift
        return tiles(stack[c - 8 : c + 9], M, self._tile, stride=stride)


def _cpu() -> str:
    try:
        return open("/proc/cpuinfo").read()
    except OSError:
        return ""
