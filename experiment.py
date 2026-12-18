"""Small, single-device reference driver. Use only authorized training images."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from augmentation import amplitude_mix, whole_image
from models import WholeVQ, WholePrior, initialize_vq, sample_codes


def prior(level):
    if level == "bottom":
        return WholePrior(level)
    net = WholePrior(level, blocks=2, dropout=.2)
    for layer in net.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = .2
    return net


def train_vq(data, updates, device):
    torch.manual_seed(10)
    rng = np.random.default_rng(10)
    vq = WholeVQ().to(device)
    initialize_vq(vq, data)
    opt = torch.optim.Adam(vq.parameters(), lr=2e-4)
    vq.train()
    for _ in range(updates):
        x = torch.as_tensor(data[rng.integers(len(data), size=8)], device=device).float()/255
        opt.zero_grad(set_to_none=True)
        pred, commit, coarse, target = vq.forward_with_top_auxiliary(x)
        loss = F.mse_loss(pred, x) + .25*(commit.mean() + F.mse_loss(coarse, target))
        loss.backward()
        opt.step()
    return vq.eval()


@torch.no_grad()
def encode(vq, data, device, mix):
    rng = np.random.default_rng(20261028)
    codes = []
    for i, item in enumerate(data):
        frame = item[0].astype(float)/255
        if mix:
            j = (i + rng.integers(1, len(data))) % len(data)
            frame, _ = amplitude_mix(frame, data[j, 0]/255, rng.uniform(0, .1))
        x = torch.as_tensor(frame, device=device, dtype=torch.float32)
        t, b = vq.encode(x[None, None])[-2:]
        codes.append((t.cpu(), b.cpu()))
    return codes


def train_prior(level, clean, mixed, updates, device):
    torch.manual_seed(20)
    rng = np.random.default_rng(20)
    net = prior(level).to(device).train()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    for step in range(updates):
        bank = mixed if mixed is not None and step % 2 else clean
        opt.zero_grad(set_to_none=True)
        for i in rng.integers(len(bank), size=4):
            t, b = (v.to(device) for v in bank[i])
            ids = t if level == "top" else b
            logits, _ = net(ids, condition=None if level == "top" else t)
            (F.cross_entropy(logits, ids)/4).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    return net.eval().cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, nargs=3, required=True, metavar=("VQ", "TOP", "BOTTOM"))
    p.add_argument("--samples", type=int, default=1)
    a = p.parse_args()
    files = sorted(f for f in a.train.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(files) < 2 or min(*a.steps, a.samples) < 1:
        p.error("Need two or more images and positive counts")
    a.output.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.stack([whole_image(f) for f in files])
    vq = train_vq(data, a.steps[0], device)
    clean = encode(vq, data, device, False)
    mixed = encode(vq, data, device, True)
    vq.cpu()
    torch.save(vq.state_dict(), a.output/"vq.pt")
    for arm, extra in [("FACT_off", None), ("FACT_on", mixed)]:
        folder = a.output/arm
        folder.mkdir()
        nets = []
        for level, steps in zip(("top", "bottom"), a.steps[1:]):
            net = train_prior(level, clean, extra, steps, device)
            torch.save(net.state_dict(), folder/(level+".pt"))
            nets.append(net)
        top, bottom = [net.to(device) for net in nets]
        vq.to(device)
        with torch.no_grad():
            for i in range(a.samples):
                t = sample_codes(top, 2*i, temperature=1.05)
                b = sample_codes(bottom, 2*i+1, t, temperature=1.05)
                x = vq.decode_code(t, b)[0, 0].clamp(0, 1)
                Image.fromarray((255*x).round().byte().cpu().numpy()).save(folder/f"{i:04d}.png")
        top.cpu()
        bottom.cpu()
        vq.cpu()


if __name__ == "__main__":
    main()
