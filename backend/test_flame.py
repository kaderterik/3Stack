from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .flame import FitQualityError, FlameModel, QualityLimits, check_quality, exp_rotation, fit, nose_visibility, project


MODEL = Path(__file__).with_name("models") / "flame-2023-open.npz"


class ProjectionTest(unittest.TestCase):
    def test_perspective_and_depth_convention(self):
        points = torch.tensor([[[0.1, 0.2, 0], [0.1, 0.2, 0.5]]])
        xy, depth = project(points, torch.eye(3)[None], torch.zeros(1, 2), torch.ones(1), torch.ones(1))
        torch.testing.assert_close(depth, torch.tensor([[1.0, 0.5]]))
        torch.testing.assert_close(xy, torch.tensor([[[0.1, 0.2], [0.2, 0.4]]]))

    def test_behind_surface_is_masked_but_visible_anchor_is_kept(self):
        vertices = np.array([[0., 0.], [1., 0.], [0., 1.]])
        anchors = np.array([[0.25, 0.25], [0.25, 0.25], [0.75, 0.75]])
        result = nose_visibility(vertices, np.ones(3), np.array([[0, 1, 2]]), anchors, np.array([1.01, 1., 1.1]))
        np.testing.assert_array_equal(result, [False, True, True])


class QualityTest(unittest.TestCase):
    def test_each_limit_rejects_independently(self):
        nominal = {"rms": .03, "noseRms": .03, "perView": [.03] * 3, "nosePerView": [.03] * 3}
        for key, bad in (("rms", .09), ("noseRms", .07), ("perView", [.03, .12, .03]),
                         ("nosePerView", [.03, .03, .09])):
            with self.subTest(key=key), self.assertRaises(FitQualityError):
                check_quality({**nominal, key: bad}, QualityLimits())
        check_quality({**nominal, "noseRms": .07}, QualityLimits(nose=.08))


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
        quality = metrics["quality"]
        self.assertEqual(set(quality["noseRegions"]), {"bridge", "dorsum", "tip", "alae"})
        self.assertEqual(len(quality["nosePerView"]), 3)
        self.assertTrue(all(sum(mask) >= 7 for mask in quality["noseVisibility"]))

    def test_previous_30_percent_nose_failure_is_rejected_by_nose_limits(self):
        views = self.capture()
        # Same perturbation and ordering as the case accepted by the prior fitter.
        old_nose_order = (168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358)
        for side in (1, 2):
            for i, index in enumerate(old_nose_order):
                views[side].landmarks[index][0] += .05 * (-1)**(side + i)
        # Keep the old general threshold permissive to isolate the new nasal gates.
        limits = QualityLimits(overall=.23, view=.30)
        with self.assertRaises(FitQualityError) as failure:
            fit(self.model, views, limits=limits)
        error = failure.exception
        self.assertEqual(error.code, "fit_quality")
        self.assertLess(error.quality["rms"], limits.overall)
        self.assertLess(max(error.quality["perView"]), limits.view)
        self.assertGreater(error.quality["noseRms"], .27)
        self.assertGreater(max(error.quality["nosePerView"]), .34)
        self.assertIn("burun hizalaması", str(error))

    def test_cropped_nose_is_not_reported_as_a_low_error_fit(self):
        views = self.capture()
        for index in (168, 6, 197, 195, 5, 4, 2):
            views[1].landmarks[index][0] = 1.1
        with self.assertRaises(FitQualityError) as failure:
            fit(self.model, views)
        self.assertEqual(failure.exception.code, "nose_coverage")
        self.assertIn("Sağ çapraz", str(failure.exception))

    def test_either_oblique_nose_changes_the_neutral_geometry(self):
        base = fit(self.model, self.capture())
        for side in (1, 2):
            with self.subTest(side=side):
                views = self.capture()
                for index in (168, 6, 197, 195, 5, 4, 2):
                    views[side].landmarks[index][0] += .004
                result = fit(self.model, views)
                base_nose = np.asarray(base["landmarks"])[self.model.ids == 4]
                fitted_nose = np.asarray(result["landmarks"])[self.model.ids == 4]
                self.assertGreater(np.linalg.norm(fitted_nose - base_nose), .0001)

    def test_two_photos_from_one_side_are_rejected(self):
        front, side, _ = self.capture()
        with self.assertRaisesRegex(ValueError, "karşılıklı"):
            fit(self.model, [front, side, side])


if __name__ == "__main__":
    unittest.main()
