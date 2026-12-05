"""Regression checks for fixed cameras and topology-preserving abstention."""

from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
import torch

from backend.flame import NOSE, FlameModel, fit
from experiments.pixel3dmm.benchmark import load_synthetic

from .camera import estimate_cameras
from .refinement import refine_nose

MODEL_PATH = Path(__file__).resolve().parents[2] / "backend/models/flame-2023-open.npz"


@unittest.skipUnless(MODEL_PATH.is_file(), "The current local FLAME model is required.")
class FixedCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = FlameModel.load(MODEL_PATH)
        cls.views, _ = load_synthetic(cls.model)
        cls.baseline = fit(cls.model, cls.views)

    def test_camera_fit_is_independent_of_nasal_image_targets_with_fixed_identity_seed(self):
        altered = deepcopy(self.views)
        for view in altered:
            for index in NOSE:
                view.landmarks[index] = [.18, .87]
        original, diagnostics = estimate_cameras(self.model, self.views, self.baseline)
        changed, repeated = estimate_cameras(self.model, altered, self.baseline)
        self.assertEqual(diagnostics, repeated)
        for first, second in zip(original, changed):
            np.testing.assert_array_equal(first[0], second[0])
            np.testing.assert_array_equal(first[1], second[1])

    def test_no_evidence_abstains_and_preserves_positions_and_topology(self):
        frames, _ = estimate_cameras(self.model, self.views, self.baseline)
        candidate, info = refine_nose(self.model, self.views, self.baseline, frames, [], [])
        self.assertFalse(info["adopted"])
        np.testing.assert_array_equal(candidate["positions"], self.baseline["positions"])
        np.testing.assert_array_equal(candidate["triangles"], self.baseline["triangles"])
