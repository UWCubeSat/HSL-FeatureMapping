import contextlib
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import feature_mapping as fm


class Tensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def to(self, device):
        return self

    def __getitem__(self, index):
        return Tensor(self.array[index])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class OptionalFeatureTests(unittest.TestCase):
    def setUp(self):
        self.torch = ModuleType("torch")
        self.torch.cuda = SimpleNamespace(is_available=lambda: False)
        self.torch.inference_mode = contextlib.nullcontext
        self.torch.from_numpy = Tensor
        self.torch.tensor = lambda value, **kwargs: Tensor(value)
        self.glue = ModuleType("lightglue")
        self.utils = ModuleType("lightglue.utils")
        self.utils.numpy_image_to_torch = Tensor
        self.utils.rbd = lambda value: value
        self.extractor = MagicMock()
        self.extractor.eval.return_value = self.extractor
        self.extractor.to.return_value = self.extractor
        self.extractor.extract.return_value = {
            "keypoints": Tensor([[[1, 1], [5, 5]]]),
            "descriptors": Tensor([[[1., 0.], [0., 1.]]]),
            "keypoint_scores": Tensor([[.9, .8]]),
        }
        self.glue.SuperPoint = MagicMock(return_value=self.extractor)
        self.matcher = MagicMock()
        self.matcher.eval.return_value = self.matcher
        self.matcher.to.return_value = self.matcher
        self.matcher.return_value = {"matches": Tensor([[0, 0], [1, 1]])}
        self.glue.LightGlue = MagicMock(return_value=self.matcher)
        self.modules = patch.dict(sys.modules, {"torch": self.torch, "lightglue": self.glue,
                                               "lightglue.utils": self.utils})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.models = patch.object(fm, "_models", SimpleNamespace())
        self.models.start()
        self.addCleanup(self.models.stop)

    def test_extraction_caches_model_and_applies_mask(self):
        image = np.zeros((8, 8, 3), np.uint8)
        mask = np.zeros((8, 8), np.uint8)
        mask[1, 1] = 255
        features = fm.extract_splg(image, mask)
        self.assertEqual(features.backend, "splg")
        np.testing.assert_array_equal(features.points_xy, [[1, 1]])
        fm.extract_splg(image)
        self.glue.SuperPoint.assert_called_once()
        with self.assertRaises(ValueError):
            fm.extract_splg(image, np.ones((2, 2)))

    def test_matcher_validates_and_handles_too_few_matches(self):
        matcher = fm.LightGlueMatcher()
        features = fm.FeatureSet(np.array([[1, 1], [5, 5]]), np.eye(2), "splg", (8, 8))
        result = matcher.match(features, features)
        self.assertEqual(result.good_match_count, 2)
        self.assertIsNone(result.transform_3x3)
        sift = fm.FeatureSet(features.points_xy, features.descriptors, "sift", (8, 8))
        with self.assertRaises(ValueError):
            matcher.match(sift, features)

    def test_matcher_estimates_transform(self):
        points = np.array([[0, 0], [20, 0], [0, 20], [20, 20], [10, 10]], np.float32)
        self.matcher.return_value = {"matches": Tensor(np.column_stack([np.arange(5), np.arange(5)]))}
        query = fm.FeatureSet(points, np.eye(5), "splg", (32, 32))
        reference = fm.FeatureSet(points + 2, np.eye(5), "splg", (32, 32))
        result = fm.LightGlueMatcher(device="cpu").match(query, reference)
        self.assertEqual(result.inlier_count, 5)
        np.testing.assert_allclose(result.transform_3x3[:2, 2], [2, 2], atol=1e-5)
