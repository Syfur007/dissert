"""Synthetic input-path test. No access to study frames or checkpoints."""

from cohort import model, model_input, fit_stats, encode, step, t, F
from pathlib import Path
import sys, csv, json, hashlib, itertools
from study import matrix


def fixtures():
    v = t.linspace(0, 1, 48).repeat(32, 1)
    gray = v.repeat(3, 1, 1)
    red = t.zeros_like(gray)
    red[0, :, :24] = 1
    color = t.stack([0.2 + 0.4 * v, 0.5 - 0.2 * v, 0.3 + 0.3 * v])
    border = color.clone()
    border[:, :6] = 0
    border[:, -6:] = 0
    return dict(
        gray=gray, red=red, color=color, border=border, constant=t.full_like(gray, 0.4)
    )


def audit():
    examples = fixtures()
    x = t.stack(list(examples.values()))
    fit = t.rand(4, 3, 64, 64, generator=t.Generator().manual_seed(8))
    rows = []
    for arm in ("split", "grb", "rgb", "ycc"):
        mu, sd = fit_stats(fit, arm)
        flat = x[-1:]
        assert t.isfinite(model_input(flat, arm, *fit_stats(flat, arm))).all()
        for stage in ("train", "native"):
            native = stage == "native"
            inp = (
                x
                if native
                else F.interpolate(x, 256, mode="bilinear", align_corners=False)
            )
            for policy in ("bounded", "mixed", "raw"):

                def cell(a, b):
                    z = model_input(inp, arm, mu, sd, a, b, policy, native)
                    if a == b == 1:
                        assert t.equal(
                            z,
                            (
                                encode(
                                    F.interpolate(
                                        x, 256, mode="bilinear", align_corners=False
                                    ),
                                    arm,
                                )
                                - mu
                            )
                            / sd,
                        )
                    # Undo only fixed training units for comparable physical cue measurements.
                    u = z * sd + mu
                    return (
                        u
                        if arm in ("split", "ycc")
                        else encode(u if arm == "rgb" else u[:, [1, 0, 2]], "ycc")
                    )

                clean = cell(1, 1)
                for a, b in itertools.product([1, 0.75, 0.5, 0.25], repeat=2):
                    out = cell(a, b)
                    dy = (out[:, :1] - cell(a, 1)[:, :1]).abs()
                    dc = (out[:, 1:] - cell(1, b)[:, 1:]).abs()
                    if policy != "mixed":
                        assert max(dy.max(), dc.max()) < 2e-6
                    for i, name in enumerate(examples):

                        def magnitude(z):
                            return z[0].std(correction=0), z[1:].square().mean().sqrt()

                        ratios = [
                            float(q / r) if r > 1e-6 else None
                            for q, r in zip(magnitude(out[i]), magnitude(clean[i]))
                        ]
                        if policy == "bounded" and name == "color":
                            assert (
                                abs(ratios[0] - a) < 2e-5 and abs(ratios[1] - b) < 2e-5
                            )
                        rows.append(
                            [
                                arm,
                                stage,
                                policy,
                                name,
                                a,
                                b,
                                *ratios,
                                float(dy[i].max()),
                                float(dc[i].max()),
                            ]
                        )
    with open("severity.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            "arm stage policy fixture a b y_sd_ratio c_rms_ratio max_y_crosstalk max_c_crosstalk".split()
        )
        w.writerows(rows)
    print(len(rows), "rows")
    for p in ("bounded", "mixed", "raw"):
        print(p, [max(r[k] for r in rows if r[2] == p) for k in [-2, -1]])


def restore(mode):
    t.manual_seed(42)
    t.use_deterministic_algorithms(True)
    net = model("split", 42)
    opt = t.optim.AdamW(net.parameters(), lr=0.001)
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, 200)
    x = t.rand(2, 3, 64, 64)
    y = (x[:, 0:1] > 0.6).float()
    mu, sd = fit_stats(x, "split")

    def update():
        loss = step(net, opt, model_input(x, "split", mu, sd, 0.5, 0.5), y)
        sched.step()
        return hashlib.sha256(
            b"".join(v.numpy().tobytes() for v in net.state_dict().values())
        ).hexdigest(), loss

    file = Path("synthetic.pt")
    if mode == "save":
        update()
        t.save(
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                rng=t.get_rng_state(),
                mu=mu,
                sd=sd,
            ),
            file.with_suffix(".tmp"),
        )
        file.with_suffix(".tmp").replace(file)
        Path("expected.json").write_text(json.dumps(update()))
    else:
        d = t.load(file, map_location="cpu", weights_only=True)
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        sched.load_state_dict(d["sched"])
        t.set_rng_state(d["rng"])
        mu, sd = d["mu"], d["sd"]
        assert list(update()) == json.loads(Path("expected.json").read_text())
        print("cold restart matched next model and loss")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "audit":
        audit()
    elif mode in ("save", "restore"):
        restore(mode)
    elif mode == "status":
        r = json.loads(Path("runs.json").read_text())
        assert r == matrix()
        print(
            len(r),
            "manifest entries,",
            sum(i["status"] == "BLOCKED" for i in r),
            "blocked",
        )
    else:
        raise SystemExit("audit | save | restore | status")
