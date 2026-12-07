"""计算逐站链路增益、基站关联、跨站干扰和等时 TDMA 速率。"""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np

from .config import dbm_to_w

NO_STATION = -1


@dataclass(frozen=True)
class RadioService:
    association: np.ndarray
    load: np.ndarray
    interference_w: np.ndarray
    sinr: np.ndarray
    rate_bps: np.ndarray


class Radio:
    def __init__(self, config, geometry):
        self.geometry = geometry
        self.config = config["radio"]
        self.station_count = len(config.stations)
        self.carrier = self.config["carrier_hz"]
        self.light_speed = config["positioning"]["c_m_s"]
        self.bandwidth = self.config["data_bandwidth_hz"]
        self.max_data_spectral_efficiency = self.config.get("max_data_spectral_efficiency_bps_hz", np.inf)
        self.data_spectral_efficiency_factor = self.config.get("data_spectral_efficiency_factor", 1.0)
        self.data_sinr_min = 10 ** (self.config.get("data_sinr_min_db", -np.inf) / 10)
        self.data_sinr_saturation = 10 ** (self.config.get("data_sinr_saturation_db", np.inf) / 10)
        self.tx_w = dbm_to_w(self.config["bs_total_tx_dbm"])
        self.threshold_w = dbm_to_w(self.config["access_power_threshold_dbm"])
        noise_psd = dbm_to_w(self.config["noise_psd_dbm_hz"] + self.config["receiver_noise_figure_db"])
        self.data_noise_w = noise_psd * self.bandwidth
        self.prs_noise_w = noise_psd * self.config["prs_noise_bandwidth_hz"]
        self.data_fraction = config["timing"]["data_s"] / config["timing"]["cycle_s"]

    def link_gains(self, points, los=None):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if los is None:
            los = self.geometry.line_of_sight(points)
        delta = points[:, None, :] - self.geometry.station_positions[None, :, :]
        horizontal = np.linalg.norm(delta[..., :2], axis=-1)
        height = points[:, 2, None]
        distance = np.linalg.norm(delta, axis=-1)
        if np.any((height <= 22.5) | (height > 300)) or np.any(horizontal > 4000) or np.any(distance <= 0):
            raise ValueError("Link outside the 3GPP UMi-AV path-loss domain")
        log_d, log_h = np.log10(distance), np.log10(height)
        carrier_term = 20 * np.log10(self.carrier / 1e9)
        free = 20 * np.log10(4 * np.pi * distance * self.carrier / self.light_speed)
        clear = np.maximum(free, 30.9 + (22.25 - 0.5 * log_h) * log_d + carrier_term)
        blocked = np.maximum(clear, 32.4 + (43.2 - 7.6 * log_h) * log_d + carrier_term)
        loss = np.where(los, clear, blocked)

        radio = self.config
        azimuth = np.degrees(np.arctan2(delta[..., 1], delta[..., 0]))
        phi = (azimuth - self.geometry.station_azimuths + 180) % 360 - 180
        theta = np.degrees(np.arctan2(horizontal, delta[..., 2]))
        horizontal_loss = 12 * (phi / radio["tx_element_horizontal_3db_deg"]) ** 2
        vertical_loss = 12 * ((theta - 90) / radio["tx_element_vertical_3db_deg"]) ** 2
        element_gain = radio["tx_element_max_gain_dbi"] - np.minimum(
            horizontal_loss + vertical_loss, radio["tx_element_max_attenuation_db"]
        )
        boresight = np.radians(90 + radio["tx_electrical_downtilt_deg"])
        phase_cycles = radio["tx_vertical_spacing_lambda"] * (np.cos(np.radians(theta)) - np.cos(boresight))
        # Reduce to a single period before evaluating the finite-array sum via sinc.
        phase_cycles -= np.rint(phase_cycles)
        count = radio["tx_vertical_elements"]
        array_gain = count * (np.sinc(count * phase_cycles) / np.sinc(phase_cycles)) ** 2
        gain = array_gain * 10 ** ((element_gain + radio["rx_antenna_gain_dbi"] - loss) / 10)
        return gain, np.asarray(los, dtype=bool)

    def associate(self, gains, active=True):
        received = self.tx_w * np.asarray(gains)
        # Station columns are in increasing station-ID order.
        strongest = received.argmax(axis=-1)
        power = np.take_along_axis(received, strongest[..., None], axis=-1)[..., 0]
        return np.where((power >= self.threshold_w) & active, strongest, NO_STATION)

    def loads(self, associations):
        connected = np.asarray(associations)
        if connected.ndim > 1:
            return (connected[..., None] == np.arange(self.station_count)).sum(axis=-2)
        return np.bincount(connected[connected >= 0], minlength=self.station_count)

    def _tdma_rate(self, sinr, users):
        efficiency = self.data_spectral_efficiency_factor * np.log2(1 + sinr)
        efficiency = np.minimum(efficiency, self.max_data_spectral_efficiency)
        efficiency = np.where(sinr >= self.data_sinr_saturation, self.max_data_spectral_efficiency, efficiency)
        efficiency = np.where(sinr < self.data_sinr_min, 0.0, efficiency)
        return self.data_fraction * self.bandwidth * efficiency / np.maximum(users, 1)

    def rates(self, gains, associations, load):
        """The common TDMA/SINR calculation for both preview and realized service."""
        received = self.tx_w * np.asarray(gains)
        associations = np.asarray(associations)
        load = np.broadcast_to(load, received.shape)
        connected = associations >= 0
        serving = np.maximum(associations, 0)[..., None]
        power = np.take_along_axis(received, serving, axis=-1)[..., 0]
        users = np.take_along_axis(load, serving, axis=-1)[..., 0]
        interferers = (load > 0) & (np.arange(self.station_count) != serving)
        interference = np.where(connected, (received * interferers).sum(axis=-1), 0)
        sinr = np.where(connected, power / (self.data_noise_w + interference), 0)
        rate = self._tdma_rate(sinr, users)
        return interference, sinr, rate

    def service(self, gains, active):
        associations = self.associate(gains, active)
        load = self.loads(associations)
        per_link_load = load[..., None, :] if associations.ndim > 1 else load
        interference, sinr, rate = self.rates(gains, associations, per_link_load)
        return RadioService(associations, load, interference, sinr, rate)

    def lower_rate_bound(self, gains, agent_count):
        """Lower-bound the rate across all associations of the other task UAVs."""
        associations = self.associate(gains)
        serving = np.maximum(associations, 0)
        received = self.tx_w * gains
        rows = np.arange(len(gains))
        desired = received[rows, serving]
        received[rows, serving] = 0
        # Each other UAV can share the serving slot or activate one additional interferer.
        strongest_first = np.sort(received, axis=1)[:, ::-1]
        interference = np.column_stack((np.zeros(len(gains)), np.cumsum(strongest_first, axis=1)))
        bound = np.full(len(gains), np.inf)
        for shared_users in range(agent_count):
            interferers = min(agent_count - 1 - shared_users, self.station_count - 1)
            sinr = desired / (self.data_noise_w + interference[:, interferers])
            users = 1 + shared_users
            rate = self._tdma_rate(sinr, users)
            bound = np.minimum(bound, rate)
        return np.where(associations >= 0, bound, 0)

    def spatial_reference_rates(self, gains, agent_count):
        """Estimate candidate rates using the serving-cell frequencies of feasible voxels."""
        serving = self.associate(gains)
        idle = self.station_count
        counts = np.bincount(np.where(serving >= 0, serving, idle), minlength=idle + 1)
        frequencies = counts / counts.sum()
        possible = np.flatnonzero(counts)
        peer_count = agent_count - 1
        received = self.tx_w * gains
        desired = received[np.arange(len(serving)), np.maximum(serving, 0)]
        rate = np.zeros(len(serving))
        for cells in combinations_with_replacement(possible, peer_count):
            unique, occupancy = np.unique(np.asarray(cells, dtype=int), return_counts=True)
            probability = prod(frequencies[cell] for cell in cells)
            probability *= factorial(peer_count) / prod(factorial(int(n)) for n in occupancy)
            users = np.ones(len(serving), dtype=int)
            interference = np.zeros(len(serving))
            for cell, count in zip(unique, occupancy, strict=True):
                if cell < idle:
                    own_cell = serving == cell
                    users += count * own_cell
                    interference += np.where(own_cell, 0, received[:, cell])
            rate += probability * self._tdma_rate(desired / (self.data_noise_w + interference), users)
        return np.where(serving >= 0, rate, 0)

    def preview(self, gains, own_association, reference_load):
        associations = self.associate(gains)
        others = np.array(reference_load, copy=True)
        if own_association >= 0:
            if others[own_association] <= 0:
                raise ValueError("Reference load does not contain the querying UAV")
            others[own_association] -= 1
        predicted_load = others + (associations[..., None] == np.arange(self.station_count))
        return self.rates(gains, associations, predicted_load)[-1]
