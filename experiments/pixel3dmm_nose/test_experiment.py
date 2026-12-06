import unittest

import numpy as np
import torch

from .evaluate import centerline
from .fixtures import square_box
from .refine import balanced, canonical_vertex_normals, normalize_xy


class PixelNoseExperimentTest(unittest.TestCase):
    def test_crop_projection_uses_original_square_offset(self):
        box = square_box(np.array([[340, 350], [560, 420]]), (800, 1000), 1.25)
        corner = np.array(box[:2], dtype=float)
        opposite = np.array(box[2:], dtype=float)
        np.testing.assert_allclose(normalize_xy(np.array([corner, (corner+opposite)/2, opposite]), box),
                                   [[0, 0], [256, 256], [512, 512]])

    def test_centerline_selects_anterior_surface(self):
        triangle = np.array([[0., 0., 1.], [2., 0., 1.], [0., 2., 3.]])
        mesh = np.vstack((triangle, triangle - [0., 0., 1.]))
        actual = centerline(mesh, np.array([[0, 1, 2], [3, 4, 5]]), [[.5, .5], [.5, 1.]])
        np.testing.assert_allclose(actual, [1.5, 2.0])

    def test_normals_use_canonical_winding(self):
        mesh = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        values = canonical_vertex_normals(mesh, torch.tensor([[0, 1, 2]]), np.array([True]))
        torch.testing.assert_close(values, torch.tensor([[0., 0., 1.]]).repeat(3, 1))

    def test_dense_regions_get_equal_total_weight(self):
        weights = balanced(np.array([1., 2., 8.]), np.array(["bridge", "bridge", "tip"]))
        torch.testing.assert_close(torch.stack([weights[:2].sum(), weights[2]]), torch.tensor([.5, .5]))
        self.assertEqual(len(balanced(np.empty(0), np.empty(0))), 0)
