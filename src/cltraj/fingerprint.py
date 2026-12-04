"""建立离线指纹地图，预览候选体素的在线服务并归一化指纹。"""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def _sigmoid(values):
    return np.exp(-np.logaddexp(0, -values))


def _cache_path(cache_dir, map_id):
    path = Path(cache_dir) / f"{map_id}.npz"
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if len(absolute) < 248 or absolute.startswith("\\\\?\\"):
        return path
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


@dataclass(frozen=True)
class FingerprintMap:
    gains: np.ndarray
    los: np.ndarray
    peb_m: np.ndarray
    map_id: str

    @classmethod
    def build(cls, config, geometry, radio, positioning, cache_dir=None):
        scene = config["scene"]
        geometry_keys = ("area_m", "voxel_edge_m", "grid_origin_m", "flight_height_min_m",
                         "flight_height_max_m", "buildings", "building_clearance_m")
        service_parameters = {"max_data_spectral_efficiency_bps_hz", "data_spectral_efficiency_factor",
                              "data_sinr_min_db", "data_sinr_saturation_db"}
        link_parameters = {key: value for key, value in config["radio"].items() if key not in service_parameters}
        inputs = {
            "geometry": {key: scene[key] for key in geometry_keys},
            "inflation": geometry.inflation, "tolerance": geometry.tolerance,
            "stations": config.stations, "radio": link_parameters,
            "positioning": config["positioning"],
            "fim_threshold": positioning.relative_threshold,
        }
        map_id = sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        cache_path = _cache_path(cache_dir, map_id) if cache_dir is not None else None
        if cache_path is not None and cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cached:
                return cls(cached["gains"], cached["los"], cached["peb_m"], map_id)

        positions = geometry.positions
        gains = np.empty((len(positions), radio.station_count))
        los = np.empty(gains.shape, dtype=bool)
        peb = np.empty(len(positions))
        for first in range(0, len(positions), 8192):
            batch = slice(first, first + 8192)
            gains[batch], los[batch] = radio.link_gains(positions[batch])
            peb[batch] = positioning.pebs(positions[batch], gains[batch], los[batch])
        result = cls(gains, los, peb, map_id)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache_path.parent, suffix=".npz", delete=False) as temporary:
                temporary_path = Path(temporary.name)
            try:
                np.savez(temporary_path, gains=gains, los=los, peb_m=peb)
                try:
                    temporary_path.replace(cache_path)
                except PermissionError:
                    if not cache_path.is_file():
                        raise
            finally:
                temporary_path.unlink(missing_ok=True)
        return result


class Fingerprint:
    def __init__(self, config, radio, offline):
        self.settings = config["fingerprint"]
        self.radio = radio
        self.offline = offline

    @staticmethod
    def _normalize(value, offset, slope):
        base = _sigmoid(-slope * offset)
        return np.clip((_sigmoid(slope * (value - offset)) - base) / (1 - base), 0, 1)

    def normalize(self, rate_bps, peb_m):
        p = self.settings
        peb_m = np.asarray(peb_m)
        inverse = np.full(peb_m.shape, np.inf)
        np.divide(1, peb_m, out=inverse, where=peb_m > 0)
        communication = self._normalize(np.asarray(rate_bps), p["required_rate_bps"] - p["delta_rate_bps"],
                                        p["alpha_rate_per_bps"])
        localization = self._normalize(inverse, 1 / (p["required_peb_m"] + p["delta_peb_m"]),
                                       p["alpha_inverse_peb_m"])
        return np.stack((communication, localization), axis=-1)

    def preview(self, voxels, own_association, reference_load):
        rate = self.radio.preview(self.offline.gains[voxels], own_association, reference_load)
        peb = self.offline.peb_m[voxels]
        return rate, peb, self.normalize(rate, peb)
