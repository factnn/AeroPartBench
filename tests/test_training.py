from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import math
import unittest
from unittest.mock import patch

if importlib.util.find_spec("torch"):
    import torch
    from aeropartbench.training import regional_pressure_loss
else:
    torch = None


@unittest.skipUnless(torch is not None, "Install the optional training dependencies.")
class TrainingTests(unittest.TestCase):
    def test_cuda_request_fails_clearly_when_unavailable(self):
        from aeropartbench.cli import main

        error_output = io.StringIO()
        with patch.object(torch.cuda, "is_available", return_value=False), redirect_stderr(error_output):
            with self.assertRaises(SystemExit) as error:
                main(["train-demo", "--from-scratch", "--device", "cuda"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("CUDA is unavailable", error_output.getvalue())

    def test_scratch_demo_uses_one_shared_initialization(self):
        from aeropartbench.cli import main
        from aeropartbench.training import demo

        starts = []

        def record_start(model, *args, **kwargs):
            starts.append(tuple(p.detach().clone() for p in model.parameters()))

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with torch.random.fork_rng(devices=[]), redirect_stdout(io.StringIO()):
            with patch.object(demo, "fit", side_effect=record_start):
                main(["train-demo", "--from-scratch", "--steps", "1"])
        self.assertEqual(len(starts), 3)
        for start in starts[1:]:
            torch.testing.assert_close(start, starts[0], rtol=0, atol=0)

    def test_paper_formula(self):
        pred = torch.tensor([2., 4., -3.], dtype=torch.float64)
        reference = torch.tensor([1., 2., 3.], dtype=torch.float64)
        area = torch.tensor([1., 2., 3.], dtype=torch.float64)
        mask = torch.tensor([True, True, False])
        result = regional_pressure_loss(pred, reference, area, mask)
        expected = math.sqrt(3 + 1e-12) / math.sqrt(6 + 1e-12)
        self.assertAlmostEqual(result.item(), expected, places=12)

    def test_each_vehicle_gets_equal_weight(self):
        prediction = torch.tensor([[2., 1.], [3., 1.]], dtype=torch.float64)
        target = torch.ones_like(prediction)
        area = torch.tensor([[1., 1.], [10., 10.]], dtype=torch.float64)
        region = torch.tensor([[True, False], [True, False]])
        result = regional_pressure_loss(prediction, target, area, region)
        self.assertAlmostEqual(result.item(), 1.5, places=11)

    def test_padding_and_inactive_cells_do_not_affect_gradients(self):
        prediction = torch.tensor([2., float("nan"), float("nan"), 1.], requires_grad=True)
        target = torch.tensor([1., float("nan"), float("nan"), 1.])
        area = torch.tensor([1., float("nan"), 1., 1.])
        region = torch.tensor([True, True, True, False])
        valid = torch.tensor([True, True, False, True])
        loss = regional_pressure_loss(prediction, target, area, region, valid_mask=valid)
        loss.backward()
        self.assertAlmostEqual(loss.detach().item(), 1.0, places=6)
        torch.testing.assert_close(prediction.grad, torch.tensor([1., 0., 0., 0.]))

    def test_half_precision_perfect_prediction_has_finite_gradient(self):
        pressure = torch.ones(2, dtype=torch.float16, requires_grad=True)
        mask = torch.ones(2, dtype=torch.bool)
        result = regional_pressure_loss(pressure, pressure.detach(), torch.ones_like(pressure), mask)
        result.backward()
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).item())
        torch.testing.assert_close(pressure.grad, torch.zeros_like(pressure))

    def test_missing_region_rejected_per_vehicle(self):
        pressure = torch.ones(2, 3)
        region = torch.tensor([[True, False, True], [False, False, False]])
        with self.assertRaisesRegex(ValueError, "Every vehicle"):
            regional_pressure_loss(pressure, pressure, torch.ones_like(pressure), region)


if __name__ == "__main__":
    unittest.main()
