import torch as t, torch.nn as nn, torch.nn.functional as F, time, os, sys, hashlib, csv, zipfile, io
from mkunet_network import MK_UNet_S, mk_irb_bottleneck
from PIL import Image
import numpy as np
from pathlib import Path

t.set_num_threads(2)
arms = "rgb ycc y cc split grb".split()


def encode(x, a):
    r, g, b = x.unbind(1)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    z = t.stack([y, (b - y) / 1.772, (r - y) / 1.402], 1)
    return dict(rgb=x, ycc=z, y=z[:, :1], cc=z[:, 1:], split=z, grb=x[:, [1, 0, 2]])[a]


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.one = nn.Conv2d(1, 2, 1, bias=False)
        self.two = nn.Conv2d(2, 4, 1, bias=False)

    def forward(self, x):
        return t.cat((self.one(x[:, :1]), self.two(x[:, 1:])), 1)


class GlobalMax(nn.Module):
    def forward(self, x):
        return x.flatten(2).max(2).values[:, :, None, None]


def model(a, seed):
    t.manual_seed(seed)
    net = MK_UNet_S()
    for layer in net.modules():
        if isinstance(getattr(layer, "max_pool", None), nn.AdaptiveMaxPool2d):
            assert layer.max_pool.output_size == 1
            layer.max_pool = GlobalMax()
    if a in ("split", "grb"):
        net.encoder1[0].pconv1[0] = Branch()
    if a == "cc":
        net.encoder1 = mk_irb_bottleneck(2, 8, 1, 1)
    return net


def step(net, opt, x, y):
    net.train()
    opt.zero_grad()
    z = net(x)[0]
    p = z.sigmoid()
    loss = 0.5 * (
        F.binary_cross_entropy_with_logits(z, y)
        + 1
        - ((2 * (p * y).sum((1, 2, 3)) + 1e-6) / ((p + y).sum((1, 2, 3)) + 1e-6)).mean()
    )
    assert t.isfinite(loss)
    loss.backward()
    opt.step()
    return loss.item()


def dice(z, y):
    p = z > 0
    return 2 * (p * y).sum() / (p.sum() + y.sum())


def smoke():
    t.manual_seed(1)
    x = t.rand(2, 3, 256, 256)
    y = (x[:, :1] > 0.7).float()
    l, u, v = encode(x, "ycc").unbind(1)
    r = l + 1.402 * v
    b = l + 1.772 * u
    assert (
        x - t.stack((r, (l - 0.299 * r - 0.114 * b) / 0.587, b), 1)
    ).abs().max() < 1e-6
    assert dice(t.tensor([1.0, 0]), t.ones(2)).item() == t.tensor(2 / 3).item()
    counts = []
    for a in arms:
        m = model(a, 42)
        opt = t.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
        i = encode(x, a)
        start = time.time()
        loss = step(m, opt, i, y)
        counts.append(sum(p.numel() for p in m.parameters()))
        print(a, counts[-1], loss, time.time() - start, flush=True)
        m.eval()
        before = {k: v.clone() for k, v in m.state_dict().items()}
        with t.inference_mode():
            z = m(i)[0]
            if isinstance(m.encoder1[0].pconv1[0], Branch):
                for g in [0.5, 0.25, 0.75, 0.5]:
                    h = (
                        m.encoder1[0]
                        .pconv1[0]
                        .register_forward_hook(
                            lambda mod, inp, o: t.cat(
                                (2 * g * o[:, :2], 2 * (1 - g) * o[:, 2:]), 1
                            )
                        )
                    )
                    q = m(i)[0]
                    h.remove()
                    if g == 0.5:
                        assert t.equal(q, z)
            assert all(t.equal(v, before[k]) for k, v in m.state_dict().items())
        buf = io.BytesIO()
        t.save((before, opt.state_dict(), t.get_rng_state()), buf)
        buf.seek(0)
        expected = step(m, opt, i, y)
        state, optim, rng = t.load(buf, weights_only=True)
        n = model(a, 5)
        o = t.optim.AdamW(n.parameters())
        n.load_state_dict(state)
        o.load_state_dict(optim)
        t.set_rng_state(rng)
        assert step(n, o, i, y) == expected and all(
            t.equal(v, n.state_dict()[k]) for k, v in m.state_dict().items()
        )
    assert counts[-1] == counts[-2]
    print("PASS")


if __name__ == "__main__" and sys.argv[1] == "smoke":
    smoke()


def fit_stats(clean_fit, arm):
    sd, mu = t.std_mean(encode(clean_fit, arm), (0, 2, 3), correction=0, keepdim=True)
    return mu, sd.clamp_min(1e-6)


def attenuate(x, a, b, policy="bounded"):
    y = encode(x, "ycc")[:, :1]
    delta = (1 - a) * (y.mean((-1, -2), keepdim=True) - y)
    if policy == "bounded":
        delta = delta.clamp(-x.amin(1, keepdim=True), 1 - x.amax(1, keepdim=True))
    elif policy not in ("mixed", "raw"):
        raise ValueError(policy)
    out = x + delta + (1 - b) * (y - x)
    return out if policy == "raw" else out.clamp(0, 1)


def model_input(x, arm, mu, sd, a=1.0, b=1.0, policy="bounded", native=False):
    # Training: resized RGB. Diagnostic: perturb at native size first.
    rgb = attenuate(x, a, b, policy)
    if native:
        rgb = F.interpolate(rgb, 256, mode="bilinear", align_corners=False)
    return (encode(rgb, arm) - mu) / sd
