"""Single post-selection test replay for a completed author-list reference."""

import argparse
import numpy as np
from clinic_reference import Path, t, data, author_keys, model, put, scores, sha


def replay(checkpoint, receipt, archive, lists, output):
    import json

    r = json.loads(receipt.read_text())
    if sha(checkpoint) != r["sha256"] or output.exists():
        raise ValueError("wrong generation or report already exists")
    d = t.load(checkpoint, weights_only=True, map_location="cpu")
    history = d["history"]
    if (
        d["key"] != r["key"]
        or [x["epoch"] for x in history] != list(range(1, 201))
        or any(x["updates"] != 93 for x in history)
    ):
        raise ValueError("incomplete run")
    selected = max(history, key=lambda row: row["validation"][0])
    best = d["best"]
    if selected["epoch"] != best["epoch"] or selected["validation"][0] != best["score"]:
        raise ValueError("selection failure")
    net = model("rgb", 42)
    net.load_state_dict(best["net"], strict=True)
    net.eval()
    keys, read = data(archive)
    keys = author_keys(lists, keys)
    if set(selected["frames"]) != set(keys[489:550]):
        raise ValueError("validation mismatch")

    def evaluate(ids):
        out = {}
        with t.inference_mode():
            for k in ids:
                x, y, n = read(k, 352)
                x = (x - t.tensor([0.485, 0.456, 0.406])[:, None, None]) / t.tensor(
                    [0.229, 0.224, 0.225]
                )[:, None, None]
                out[k] = scores(net(x[None])[0], y[None], n[None])
        return out

    check = evaluate(keys[489:550])
    delta = float(
        np.max(
            np.abs(
                np.array(list(check.values()))
                - np.array([selected["frames"][k] for k in check])
            )
        )
    )
    if delta > 0.002:
        raise ValueError(f"validation parity failed {delta}")
    test = evaluate(keys[550:])
    put(
        output,
        dict(
            checkpoint=sha(checkpoint),
            epoch=best["epoch"],
            validation=selected["validation"],
            cpu_frame_max_delta=delta,
            test=test,
            mean=np.mean(list(test.values()), axis=0).tolist(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("checkpoint", "receipt", "archive", "lists", "output"):
        p.add_argument(k, type=Path)
    replay(**vars(p.parse_args()))
