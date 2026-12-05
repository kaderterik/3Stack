import unittest

import numpy as np
import torch

from .observations import exterior_path
from .refine import intersecting_pairs, outline_at_rows, symmetric_contour_rms, valid_mesh


class GeometryTest(unittest.TestCase):
    def test_contour_selects_the_correct_side_and_preserves_gradients(self):
        vertices = torch.tensor([[10., 0.], [20., 10.], [-10., 0.], [-20., 10.]], requires_grad=True)
        edges = torch.tensor([[0, 1], [2, 3]])
        rows = torch.tensor([2., 7.])
        for side in (-1, 1):
            outline = outline_at_rows(vertices, edges, rows, side)
            torch.testing.assert_close(outline[:, 0], side * (10 + rows))
        outline[:, 0].sum().backward()
        self.assertTrue(torch.isfinite(vertices.grad).all())
        self.assertGreater(float(vertices.grad.abs().sum()), 0)

    def test_two_way_metric_penalizes_unmatched_mesh_extent(self):
        observed = torch.tensor([[0., 0.], [0., 1.]])
        predicted = torch.tensor([[0., 0.], [0., 1.], [0., 4.]])
        self.assertGreater(float(symmetric_contour_rms(observed, predicted)), 0)
        torch.testing.assert_close(symmetric_contour_rms(observed, predicted), symmetric_contour_rms(predicted, observed))

    def test_new_triangle_crossing_and_flip_are_detected(self):
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        a = np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],
                      [.5,.5,1.],[1.,.5,1.],[.5,1.,1.]])
        motion = np.array([False, False, False, True, True, True])
        b = a.copy()
        b[3,2] = -1
        self.assertEqual(intersecting_pairs(a,faces,motion),set())
        self.assertEqual(intersecting_pairs(b,faces,motion),{(0,1)})
        self.assertEqual(valid_mesh(a,b,faces,motion,set())["new_crossings"],1)
        b = a.copy()
        b[[3,4]] = b[[4,3]]
        self.assertEqual(valid_mesh(a,b,faces,motion,set())["flipped_or_degenerate"],1)

    def test_front_does_not_use_internal_shadow_as_a_silhouette(self):
        image = np.zeros((50, 50, 3))
        observations = np.zeros((468, 2))
        contour, _ = exterior_path(image, observations, 0)
        self.assertIsNone(contour)


if __name__ == "__main__":
    unittest.main()
