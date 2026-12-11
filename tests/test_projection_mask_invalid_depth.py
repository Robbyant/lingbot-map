import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))

from benchmark.geometry.projection import depth_to_point_cloud


def test_depth_to_point_cloud_filters_invalid_depth_when_mask_is_provided():
    depth = np.array([[1.0, 0.0], [np.nan, 2.0]], dtype=np.float64)
    intrinsics = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    mask = np.ones_like(depth, dtype=bool)

    cloud = depth_to_point_cloud(depth, intrinsics, mask=mask)

    assert cloud["xyz"].shape == (2, 3)
    assert np.all(np.isfinite(cloud["xyz"]))
    assert np.all(cloud["xyz"][:, 2] > 0)
