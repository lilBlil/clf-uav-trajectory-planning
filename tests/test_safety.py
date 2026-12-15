"""覆盖建筑避障、连续运动冲突和联合动作映射。"""

import numpy as np

from cltraj.safety import Safety


def test_midstep_exchange_is_rejected_even_when_both_endpoints_are_separated(small_config, world):
    geometry = world.geometry
    voxels = np.array([geometry.voxel_id(p) for p in ([2.5, 2.5, 32.5], [7.5, 2.5, 32.5])])
    actions = [np.flatnonzero((geometry.offsets == offset).all(axis=1))[0] for offset in ((1, 0, 0), (-1, 0, 0))]
    safety = Safety(small_config, geometry)
    result = safety.apply(voxels, np.array(actions))
    assert result.actions.tolist() == [0, 0]
    assert result.intervention.tolist() == [True, True]
    assert result.min_separation_m == 5

    alternatives = np.array([actions, [0, 0]])
    for candidate, batched in zip(alternatives, safety.apply_batch(voxels, alternatives), strict=True):
        expected = safety.apply(voxels, candidate)
        np.testing.assert_array_equal(batched.actions, expected.actions)
        np.testing.assert_array_equal(batched.destinations, expected.destinations)
        np.testing.assert_array_equal(batched.intervention, expected.intervention)
        assert batched.min_separation_m == expected.min_separation_m
