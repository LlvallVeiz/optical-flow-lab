"""CLI smoke tests: run subcommands via subprocess and via main()."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from optical_flow_lab.cli import main  # noqa: E402


def run_cli(args, cwd):
    """Run ``python3 -m optical_flow_lab ...`` in a subprocess."""
    env = dict(os.environ)
    env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "optical_flow_lab", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


class TestCLI(unittest.TestCase):
    def test_help_exits_zero(self):
        result = run_cli(["--help"], cwd=PROJECT_ROOT)
        self.assertEqual(result.returncode, 0)
        self.assertIn("generate", result.stdout)

    def test_generate_lk_evaluate_pipeline(self):
        """Required smoke test: generate -> lk -> evaluate end to end."""
        with tempfile.TemporaryDirectory() as tmp:
            seq_path = os.path.join(tmp, "seq.npz")

            gen = run_cli(
                ["generate", "--out", seq_path, "--frames", "5", "--vx", "2", "--vy", "1", "--seed", "42"],
                cwd=tmp,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            self.assertTrue(os.path.exists(seq_path))
            gen_info = json.loads(gen.stdout)
            self.assertEqual(gen_info["frames"], 5)

            lk = run_cli(["lk", "--input", seq_path, "--pair", "0"], cwd=tmp)
            self.assertEqual(lk.returncode, 0, lk.stderr)
            lk_info = json.loads(lk.stdout)
            self.assertEqual(lk_info["method"], "lucas-kanade")
            self.assertGreater(lk_info["tracked"], 0)

            ev = run_cli(["evaluate", "--input", seq_path, "--pair", "0"], cwd=tmp)
            self.assertEqual(ev.returncode, 0, ev.stderr)
            report = json.loads(ev.stdout)
            self.assertIn("horn_schunck", report)
            self.assertLess(
                report["horn_schunck"]["epe_all"]["mean"],
                report["zero_flow_baseline"]["dense_epe_all_mean"],
            )

    def test_hs_track_and_plot_via_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            seq_path = os.path.join(tmp, "seq.npz")
            self.assertEqual(
                main(["generate", "--out", seq_path, "--frames", "4", "--seed", "3"]), 0
            )
            self.assertEqual(main(["hs", "--input", seq_path, "--iterations", "50"]), 0)
            self.assertEqual(main(["track", "--input", seq_path]), 0)

            png_path = os.path.join(tmp, "flow.png")
            self.assertEqual(
                main(["plot", "--input", seq_path, "--kind", "hs", "--iterations", "50", "--out", png_path]),
                0,
            )
            self.assertTrue(os.path.exists(png_path))
            self.assertGreater(os.path.getsize(png_path), 1000)

            epe_png = os.path.join(tmp, "epe.png")
            self.assertEqual(
                main(["plot", "--input", seq_path, "--kind", "epe", "--iterations", "50", "--out", epe_png]),
                0,
            )
            self.assertTrue(os.path.exists(epe_png))

    def test_pyramid_lk_via_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            seq_path = os.path.join(tmp, "fast.npz")
            self.assertEqual(
                main(["generate", "--out", seq_path, "--frames", "3", "--vx", "12", "--vy", "0"]), 0
            )
            self.assertEqual(main(["lk", "--input", seq_path, "--pyramid", "--levels", "4"]), 0)

    def test_bad_pair_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            seq_path = os.path.join(tmp, "seq.npz")
            self.assertEqual(main(["generate", "--out", seq_path, "--frames", "3"]), 0)
            with self.assertRaises(SystemExit):
                main(["lk", "--input", seq_path, "--pair", "99"])


if __name__ == "__main__":
    unittest.main()
