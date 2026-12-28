import subprocess, sys, tempfile, unittest
from pathlib import Path
from far import HERE, get, guard, matrix


class Runner(unittest.TestCase):
    def test_entrypoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "cold"
            ref = Path(tmp) / "reference"

            def run(stage, *args, work=w, fail=False):
                cmd = (
                    [stage + ".py", "far"]
                    if stage in ("train", "evaluate")
                    else ["far.py", stage]
                )
                r = subprocess.run(
                    [sys.executable, *cmd, work, *args],
                    cwd=HERE,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r.returncode != 0, fail, r.stderr)
                return r.stdout

            run("fixture")
            run("fixture", work=ref)
            frames = get(w / "manifest.json")["frames"]
            self.assertEqual(sum(r["role"] == "excluded" for r in frames), 1)
            r = next(x for x in frames if x["role"] == "fit")
            with self.assertRaises(ValueError):
                guard(
                    frames + [dict(r, role="validation", pixel_hash="x", frame="other")]
                )
            with self.assertRaises(ValueError):
                guard(frames + [dict(r, frame="other")])
            ids = [j["id"] for j in matrix()]
            args = [x for j in ids for x in ("--job", j)]
            single = ["--job", "far-split-photo-42"]
            run("train", *single, *single, fail=True)
            self.assertEqual(
                run("train", *args, "--stop-after", "1").count("partial"), 24
            )
            self.assertEqual(run("status").count("partial"), 24)
            self.assertEqual(run("train", *args).count("train complete"), 24)
            self.assertEqual(run("train", *args).count("skipped"), 24)
            run("train", *single, work=ref)

            def curve(root):
                data = get(root / single[1] / "curves.json")
                for row in data:
                    del row["seconds"]
                return data

            self.assertEqual(curve(w), curve(ref))
            self.assertEqual(run("evaluate", *args).count("evaluate complete"), 24)
            self.assertEqual(run("status").count("evaluate complete"), 24)
            for j in ids:
                report = get(w / j / "report.json")
                self.assertTrue(report["synthetic"])
                for row in report["results"].values():
                    self.assertEqual(set(row["patients"]), {"patient6", "patient7"})
                    self.assertEqual(row["alarm"]["full"]["frames"], 3)
                    self.assertEqual(
                        set(row["normal_frames"]), {"patient10", "patient11"}
                    )
            (w / single[1] / "report.json").write_text("{}")
            run("status", fail=True)
            (ref / "manifest.json").write_text("{}")
            run("status", work=ref, fail=True)
