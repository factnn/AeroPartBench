from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from aeropartbench import score_npz
from aeropartbench.cli import main


class CLITests(unittest.TestCase):
    def test_npz_round_trip_and_legacy_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "example.npz"
            output = Path(directory) / "scores.json"
            with redirect_stdout(io.StringIO()):
                main(["score-demo", "--output", str(source)])
                main([str(source), "--dataset", "star", "--units", "coef", "--output", str(output)])
            legacy = json.loads(output.read_text())
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                main(["score", str(source), "--dataset", "star", "--units", "coef"])
            self.assertEqual(json.loads(stdout.getvalue()), legacy)
            direct = score_npz(source, dataset="star", units="coef")
            for key, value in zip("GBW", (20., 100., 300.)):
                self.assertAlmostEqual(direct[f"force.{key}_counts"], value)


if __name__ == "__main__":
    unittest.main()
