"""计算 PRS 测距方差、TDOA 差分协方差及位置误差下界。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PositionFix:
    anchors: np.ndarray
    reference: int | None
    range_variance_m2: np.ndarray
    tdoa_covariance_m2: np.ndarray
    peb_m: float

    @property
    def valid(self):
        return np.isfinite(self.peb_m)


class Positioning:
    def __init__(self, config, radio):
        settings = config["positioning"]
        self.radio = radio
        self.station_positions = radio.geometry.station_positions
        self.station_ids = np.asarray([row["id"] for row in config.stations])
        self.c = settings["c_m_s"]
        self.sync_variance = (self.c * settings["sync_residual_std_s"]) ** 2
        self.kappa = settings["kappa_prs_m2"]
        self.min_anchors = settings["min_anchor_count"]
        self.relative_threshold = config["numerics"]["fim_relative_eigenvalue_threshold"]

    def nominal_time_corrected_differences(self, receive_s, transmit_s):
        """Return reference-minus-other TDOA mapped to meters, reference first."""
        corrected = np.asarray(receive_s) - np.asarray(transmit_s)
        return self.c * (corrected[..., :1] - corrected[..., 1:])

    def _inputs(self, points, gains, los):
        direction = np.atleast_2d(points)[:, None, :] - self.station_positions
        distance = np.linalg.norm(direction, axis=-1)
        unit = direction / np.where(distance > 0, distance, 1)[..., None]
        rx_power = self.radio.tx_w * np.atleast_2d(gains)
        available = np.atleast_2d(los) & (rx_power >= self.radio.threshold_w) & (distance > 0)
        snr = rx_power / self.radio.prs_noise_w
        variance = np.full(snr.shape, np.inf)
        np.divide(self.kappa, snr, out=variance, where=snr > 0)
        variance += self.sync_variance
        return unit, available, variance

    def _peb(self, information, available_count):
        eigenvalues = np.linalg.eigvalsh(information)
        good = ((available_count >= self.min_anchors) & (eigenvalues[..., -1] > 0)
                & (eigenvalues[..., 0] > self.relative_threshold * eigenvalues[..., -1]))
        inverse = np.full(eigenvalues.shape, np.inf)
        np.divide(1.0, eigenvalues, out=inverse, where=good[..., None])
        return np.sqrt(inverse.sum(axis=-1))

    def pebs(self, points, gains, los):
        """Equivalent FIM after eliminating the common clock via weighted centering."""
        unit, available, variance = self._inputs(points, gains, los)
        weight = np.where(available, 1 / variance, 0.0)
        total = weight.sum(axis=1, keepdims=True)
        center = (unit * weight[..., None]).sum(axis=1) / np.where(total > 0, total, 1.0)
        adjusted = unit - center[:, None, :]
        information = adjusted.swapaxes(1, 2) @ (adjusted * weight[..., None])
        return self._peb(information, available.sum(axis=1))

    def fix(self, point, gains, los):
        """Inspect the explicit reference-anchor covariance from equations 3.14–3.16."""
        unit, available, variance = self._inputs(point, gains, los)
        local_ids = np.flatnonzero(available[0])
        anchors = self.station_ids[local_ids]
        range_variance = variance[0, local_ids]
        if len(anchors) < 2:
            reference = int(anchors[0]) if len(anchors) else None
            return PositionFix(anchors, reference, range_variance, np.empty((0, 0)), np.inf)
        covariance = np.diag(range_variance[1:]) + range_variance[0]
        design = unit[0, local_ids[0]] - unit[0, local_ids[1:]]
        information = design.T @ np.linalg.solve(covariance, design)
        peb = float(self._peb(information, len(anchors)))
        return PositionFix(anchors, int(anchors[0]), range_variance, covariance, peb)
