"""覆盖体素索引、建筑遮挡、可行边和导航距离。"""

import numpy as np
import pytest

from cltraj.geometry import segments_hit_box


def test_box_touching_counts_as_blocked():
    starts = np.array([[-1, 0, 1], [-1, 0, 1.1], [-1, 0.5, 0.5]])
    ends = np.array([[2, 0, 1], [2, 0, 1.1], [-0.5, 0.5, 0.5]])
    assert segments_hit_box(starts, ends, np.zeros(3), np.ones(3), 1e-9).tolist() == [True, False, False]


def test_navigation_distance_on_voxel_graph(world):
    geometry = world.geometry
    start = geometry.voxel_id([2.5, 2.5, 32.5], require_center=True)
    goal = geometry.voxel_id([12.5, 7.5, 32.5], require_center=True)
    assert geometry.navigation_distances([goal])[start] == pytest.approx(5 + np.sqrt(50))


def test_service_restriction_removes_incoming_edges_and_cached_paths(world):
    geometry = world.geometry
    start = geometry.voxel_id([2.5, 2.5, 32.5], require_center=True)
    goal = geometry.voxel_id([12.5, 7.5, 32.5], require_center=True)
    assert np.isfinite(geometry.navigation_distances([goal])[start])
    permitted = np.ones(len(geometry.positions), dtype=bool)
    permitted[start] = False
    geometry.restrict_voxels(permitted)
    assert (geometry.adjacent[start] == -1).all()
    assert not (geometry.adjacent == start).any()
    assert not np.isfinite(geometry.navigation_distances([goal])[start])
