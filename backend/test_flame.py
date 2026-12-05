from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from .flame import FlameModel, exp_rotation, fit, project


MODEL = Path(__file__).with_name("models") / "flame-2023-open.npz"


class ProjectionTest(unittest.TestCase):
    def test_perspective_and_depth_convention(self):
        points = torch.tensor([[[0.1, 0.2, 0], [0.1, 0.2, 0.5]]])
        xy, depth = project(points, torch.eye(3)[None], torch.zeros(1, 2), torch.ones(1), torch.ones(1))
        torch.testing.assert_close(depth, torch.tensor([[1.0, 0.5]]))
        torch.testing.assert_close(xy, torch.tensor([[[0.1, 0.2], [0.2, 0.4]]]))


@unittest.skipUnless(MODEL.is_file(), "Official FLAME bundle is required for the integration test.")
class MultiViewFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = FlameModel.load(MODEL)

    def capture(self):
        model = self.model
        beta = torch.zeros(model.identity.shape[-1])
        beta[:4] = torch.tensor([1.1, -0.75, 0.8, 0.65])
        expression = torch.zeros(3, model.expression.shape[-1])
        expression[:, :2] = torch.tensor([[0.55, 0.15], [-0.60, 0.3], [0.4, -0.6]])
        angles = torch.tensor([0.0, 0.57, -0.67])
        rotations = exp_rotation(torch.stack([angles*0, angles, angles*0], dim=1))
        neutral = model.anchor_template + torch.einsum("lck,k->lc", model.anchor_identity, beta)
        anchors = neutral[None] + torch.einsum("lck,vk->vlc", model.anchor_expression, expression)
        xy, _ = project(
            anchors, rotations, torch.tensor([[0.01, -0.015], [0.05, 0.02], [-0.036, -0.02]]),
            torch.tensor([0.67, 0.57, 0.86]), torch.tensor([1.19, 1.04, 1.55]),
        )
        views = []
        for i, angle in enumerate(angles):
            landmarks = torch.full((468, 2), 0.5)
            landmarks[model.ids, 0] = 0.5 + xy[i, :, 0]
            landmarks[model.ids, 1] = 0.5 - xy[i, :, 1] * (800 / 1000)
            q = [0, float((angle / 2).sin()), 0, float((angle / 2).cos())]
            views.append(SimpleNamespace(width=800, height=1000, landmarks=landmarks.tolist(), rotation=q))
        return views

    def test_shared_shape_expression_and_camera_reduce_error(self):
        result = fit(self.model, self.capture())
        metrics = result["metrics"]
        self.assertEqual(len(result["positions"]), 5023)
        self.assertEqual(len(result["landmarks"]), 118)
        self.assertEqual([len(view) for view in result["views"]], [5023] * 3)
        self.assertEqual([len(view) for view in result["anchorUV"]], [105] * 3)
        self.assertLess(metrics["optimized"]["normalizedRms"], metrics["cameraOnly"]["normalizedRms"] * 0.75)
        self.assertLess(metrics["optimized"]["noseRms"], metrics["initial"]["noseRms"] * 0.50)
        self.assertGreater(metrics["shapeL2"], 0.25)
        self.assertGreater(max(metrics["expressionL2"]), 0.05)

    def test_two_photos_from_one_side_are_rejected(self):
        front, side, _ = self.capture()
        with self.assertRaisesRegex(ValueError, "karşılıklı"):
            fit(self.model, [front, side, side])


if __name__ == "__main__":
    unittest.main()
