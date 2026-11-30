"""覆盖测距方差、参考站引入的相关性和位置误差下界。"""

import numpy as np
import pytest


def test_common_reference_covariance_matches_batched_peb(world):
    positioning = world.positioning
    point = np.array([12.5, 12.5, 32.5])
    gains, los = np.full(4, 1e-9), np.ones(4, dtype=bool)
    fix = positioning.fix(point, gains, los)
    assert fix.reference == 1 and np.isfinite(fix.peb_m)
    assert fix.tdoa_covariance_m2[0, 1] == pytest.approx(fix.range_variance_m2[0])
    assert fix.tdoa_covariance_m2[0, 0] == pytest.approx(fix.range_variance_m2[:2].sum())
    assert positioning.pebs(point, gains, los)[0] == pytest.approx(fix.peb_m, rel=1e-12)
    los[2] = False
    assert not positioning.fix(point, gains, los).valid


def test_known_transmit_offsets_and_shared_clock_cancel(world):
    positioning = world.positioning
    transmit = np.array([0.0, 0.001, 0.002])
    distances = np.array([30, 60, 90])
    receive = transmit + distances / positioning.c + 0.007
    np.testing.assert_allclose(positioning.nominal_time_corrected_differences(receive, transmit), [-30, -60])
