"""覆盖离线地图查询、候选预览和负载更新。"""

import numpy as np

from cltraj.env import World
from cltraj.fingerprint import Fingerprint


def test_offline_round_trip_and_invalid_positioning_normalize_to_zero(small_config, tmp_path):
    world = World.build(small_config, tmp_path / "maps")
    reloaded = World.build(small_config, tmp_path / "maps")
    assert world.offline.map_id == reloaded.offline.map_id
    np.testing.assert_array_equal(world.offline.peb_m, reloaded.offline.peb_m)
    model = Fingerprint(small_config, world.radio, world.offline)
    np.testing.assert_allclose(model.normalize([0, np.inf], [np.inf, 0]), [[0, 0], [1, 1]], atol=1e-10)
    np.testing.assert_allclose(model.normalize([9973333.333333334], [np.inf]), [[0.95, 0]], atol=1e-10)
