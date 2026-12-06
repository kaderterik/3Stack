import unittest

import numpy as np

from backend.flame import FlameModel
from experiments.nose_45.analysis import regional_vertices
from experiments.nose_silhouette.refine import nasal_window
from .refinement import LOWER_LANDMARKS, Rules, adapt, assess, geometry_support, remove_line


def observed(steps):
    return [[{"step": step, "support_rows": 8, "contour_confidence": .9} for step in variant]
            for variant in steps]


class AdaptiveEvidenceTest(unittest.TestCase):
    def test_affine_camera_drift_is_removed(self):
        rows = np.array([4, 12, 18, 32, 41])
        residual = remove_line(.1 + .03 * rows, rows)
        np.testing.assert_allclose(residual, 0, atol=1e-12)

    def test_opposite_directions_do_not_activate(self):
        evidence = observed([(.004,-.004), (.004,-.004)])
        self.assertIn("do not corroborate", assess(evidence, Rules())["reason"])

    def test_camera_uncertainty_can_veto_same_nominal_sign(self):
        evidence = observed([(.004,.004),(-.001,.003)])
        self.assertIn("camera sensitivity", assess(evidence, Rules())["reason"])

    def test_agreement_is_eligible(self):
        evidence = observed([(.004,.0038),(.0036,.0042),(.0041,.0037)])
        self.assertIsNone(assess(evidence, Rules())["reason"])


class AdaptiveGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = FlameModel.load("backend/models/flame-2023-open.npz")

    def test_exact_B_without_contours(self):
        points = self.model.template.numpy()
        baseline = {"positions": points.tolist()}
        result, audit = adapt(self.model, [None] * 3, baseline, [])
        self.assertIs(result, baseline)
        self.assertFalse(audit["accepted"])

    def test_dorsal_bases_never_move_lateral_or_protected_vertices(self):
        model = self.model
        points = model.template.numpy()
        anchors = model.anchor_vertices[np.isin(model.ids, LOWER_LANDMARKS)].numpy()
        nodes, names = regional_vertices(model)
        protected = nodes[np.isin(names, ("tip", "alae"))]
        outside = nasal_window(model.template.numpy()) == 0
        for delta in geometry_support(model, points).values():
            self.assertTrue((delta[:, :2] == 0).all())
            self.assertTrue((delta[anchors] == 0).all())
            self.assertTrue((delta[protected] == 0).all())
            self.assertTrue((delta[outside] == 0).all())
            self.assertGreater(float(delta[:, 2].max()), .1)
