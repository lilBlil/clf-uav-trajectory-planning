"""覆盖基站关联、负载、同频干扰和周期平均速率。"""

from itertools import product

import numpy as np
import pytest

def test_tdma_and_interference_include_other_active_stations_below_access_threshold(world):
    radio = world.radio
    gains = np.array([[1e-9, 1e-14, 0, 0], [1e-9, 0, 0, 0], [0, 1e-9, 0, 0]])
    service = radio.service(gains, np.ones(3, dtype=bool))
    assert service.association.tolist() == [0, 0, 1]
    assert service.load.tolist() == [2, 1, 0, 0]
    assert service.interference_w[0] == pytest.approx(radio.tx_w * 1e-14, abs=0)
    expected = radio.data_fraction * radio.bandwidth / 2 * np.log2(1 + service.sinr[0])
    assert service.rate_bps[0] == pytest.approx(expected)
    assert radio.preview(gains[0], 0, service.load) == pytest.approx(expected)


def test_rate_bound_covers_all_other_uav_associations(world):
    radio = world.radio
    gains = np.array([[1e-9, 7e-10, 4e-10, 2e-10], [0, 0, 0, 0]])
    bounds = radio.lower_rate_bound(gains, 3)
    rates = []
    for other_stations in product(range(-1, radio.station_count), repeat=2):
        load = radio.loads([0, *other_stations])
        rates.append(radio.rates(gains[0], 0, load)[2])
    assert bounds[0] == pytest.approx(min(rates))
    assert bounds[1] == 0


def test_stations_with_no_active_task_users_remain_idle(world):
    radio = world.radio
    gains = np.array([[1e-9, 4e-10, 8e-10, 2e-10]])
    service = radio.service(gains, np.array([False]))
    assert service.association.tolist() == [-1]
    assert not service.load.any()
    assert not service.interference_w.any()
    assert not service.rate_bps.any()
