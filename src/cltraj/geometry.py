"""构建城市体素与可行图，处理建筑遮挡和导航距离。"""

from heapq import heappop, heappush
import numpy as np


def segments_hit_box(start, end, low, high, tolerance):
    """Closed-segment/AABB slab test, with broadcasting over segments."""
    start = np.asarray(start)
    delta = np.asarray(end) - start
    stationary = np.abs(delta) <= tolerance
    divisor = np.where(stationary, 1.0, delta)
    first = (low - tolerance - start) / divisor
    second = (high + tolerance - start) / divisor
    lower = np.where(stationary, -np.inf, np.minimum(first, second))
    upper = np.where(stationary, np.inf, np.maximum(first, second))
    outside = stationary & ((start < low - tolerance) | (start > high + tolerance))
    enter = np.maximum(lower.max(axis=-1), 0.0)
    leave = np.minimum(upper.min(axis=-1), 1.0)
    return (~outside.any(axis=-1)) & (enter <= leave)


class Geometry:
    def __init__(self, config, *, build_adjacency=True):
        scene, motion = config["scene"], config["motion"]
        self.origin = np.asarray(scene["grid_origin_m"], dtype=float)
        self.extent = np.asarray(scene["area_m"], dtype=float)
        self.edge = float(scene["voxel_edge_m"])
        self.tolerance = config["numerics"]["geometry_tolerance_m"]
        self.shape = tuple(np.floor((self.extent + self.tolerance) / self.edge).astype(int))
        if min(self.shape) < 1:
            raise ValueError("The scene contains no whole voxels")
        centers = np.asarray([row["center_m"] for row in scene["buildings"]], dtype=float).reshape(-1, 3)
        half = np.asarray([row["size_m"] for row in scene["buildings"]], dtype=float).reshape(-1, 3) / 2
        self.building_low, self.building_high = centers - half, centers + half
        self.offsets = np.asarray(motion["action_offsets"])
        self.action_lengths = np.linalg.norm(self.offsets, axis=1) * self.edge
        self.max_step = motion["max_speed_m_s"] * config["timing"]["move_s"]
        self.inflation = motion["segment_obstacle_inflation_m"]
        self.station_positions = np.asarray([row["position_m"] for row in config.stations])
        self.station_azimuths = np.asarray([row["azimuth_deg"] for row in config.stations])

        z = self.origin[2] + (np.arange(self.shape[2]) + 0.5) * self.edge
        height_mask = (z >= scene["flight_height_min_m"]) & (z <= scene["flight_height_max_m"])
        feasible = np.broadcast_to(height_mask, self.shape).copy()
        self.flight_voxel_count = int(feasible.sum())
        clearance = scene["building_clearance_m"]
        for low, high in zip(self.building_low, self.building_high, strict=True):
            margin = max(clearance + self.edge / 2, self.inflation)
            indices = self._indices_in_box(low - margin, high + margin)
            centers = self.centers(indices)
            gap = np.maximum(np.maximum(low - (centers + self.edge / 2),
                                        (centers - self.edge / 2) - high), 0)
            overlap = (gap <= self.tolerance).all(axis=1)
            too_close = np.linalg.norm(gap, axis=1) < clearance - self.tolerance
            inside_inflation = ((centers >= low - self.inflation - self.tolerance)
                                & (centers <= high + self.inflation + self.tolerance)).all(axis=1)
            feasible[tuple(indices[overlap | too_close | inside_inflation].T)] = False

        self.indices = np.argwhere(feasible)
        self.positions = self.centers(self.indices)
        if not len(self.positions):
            raise ValueError("The flight band contains no feasible voxel centers")
        self.ids = np.full(self.shape, -1, dtype=np.int32)
        self.ids[tuple(self.indices.T)] = np.arange(len(self.indices))
        self.adjacent = self._build_adjacency() if build_adjacency else None
        self._navigation_cache = {}

    def restrict_voxels(self, allowed):
        """Apply a common endpoint constraint while retaining voxel indices and physical geometry."""
        allowed_edges = allowed[:, None] & allowed[np.maximum(self.adjacent, 0)]
        self.adjacent = np.where(allowed_edges, self.adjacent, -1)
        self._navigation_cache.clear()

    def centers(self, indices):
        return self.origin + (np.asarray(indices) + 0.5) * self.edge

    def _indices_in_box(self, low, high):
        # Flooring/ceiling conservatively includes boundary candidates.
        first = np.maximum(0, np.floor((low - self.origin) / self.edge - 0.5).astype(int))
        last = np.minimum(self.shape, np.ceil((high - self.origin) / self.edge + 0.5).astype(int))
        ranges = [np.arange(a, b) for a, b in zip(first, last, strict=True)]
        return np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)

    def _build_adjacency(self):
        adjacent = np.full((len(self.positions), len(self.offsets)), -1, dtype=np.int32)
        adjacent[:, 0] = np.arange(len(self.positions))
        reverse = {tuple(row): n for n, row in enumerate(self.offsets)}
        for action, offset in enumerate(self.offsets[1:], start=1):
            opposite = reverse[tuple(-offset)]
            if action > opposite or self.action_lengths[action] > self.max_step + self.tolerance:
                continue
            dest = self.indices + offset
            in_grid = ((dest >= 0) & (dest < self.shape)).all(axis=1)
            origin_ids = np.flatnonzero(in_grid)
            adjacent[origin_ids, action] = self.ids[tuple(dest[in_grid].T)]
            shift = self.edge * offset
            for low, high in zip(self.building_low - self.inflation, self.building_high + self.inflation, strict=True):
                indices = self._indices_in_box(low - np.maximum(shift, 0), high - np.minimum(shift, 0))
                ids = self.ids[tuple(indices.T)]
                ids = ids[ids >= 0]
                ids = ids[adjacent[ids, action] >= 0]
                if len(ids):
                    blocked = segments_hit_box(self.positions[ids], self.positions[adjacent[ids, action]],
                                               low, high, self.tolerance)
                    adjacent[ids[blocked], action] = -1
            starts = np.flatnonzero(adjacent[:, action] >= 0)
            adjacent[adjacent[starts, action], opposite] = starts
        return adjacent

    def voxel_id(self, position, *, require_center=False):
        point = np.asarray(position, dtype=float)
        indices = np.floor((point - self.origin) / self.edge).astype(int)
        if ((indices < 0) | (indices >= self.shape)).any():
            raise ValueError(f"Position is outside the voxel grid: {position}")
        voxel = int(self.ids[tuple(indices)])
        if voxel < 0 or (require_center and not np.allclose(point, self.positions[voxel], atol=self.tolerance, rtol=0)):
            raise ValueError(f"Position is not a feasible {'voxel center' if require_center else 'voxel'}: {position}")
        return voxel

    def line_of_sight(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        clear = np.ones((len(points), len(self.station_positions)), dtype=bool)
        for station_index, station in enumerate(self.station_positions):
            observable = clear[:, station_index]
            ray_low, ray_high = np.minimum(points, station), np.maximum(points, station)
            for low, high in zip(self.building_low, self.building_high, strict=True):
                candidates = np.flatnonzero(observable
                    & (ray_low[:, 0] <= high[0] + self.tolerance) & (ray_high[:, 0] >= low[0] - self.tolerance)
                    & (ray_low[:, 1] <= high[1] + self.tolerance) & (ray_high[:, 1] >= low[1] - self.tolerance)
                    & (ray_low[:, 2] <= high[2] + self.tolerance) & (ray_high[:, 2] >= low[2] - self.tolerance))
                if len(candidates):
                    blocked = segments_hit_box(station, points[candidates], low, high, self.tolerance)
                    observable[candidates[blocked]] = False
        return clear

    def navigation_distances(self, goals, *, voxel_penalty=None):
        """Shortest distance or distance weighted by the mean endpoint penalty."""
        goals = tuple(int(goal) for goal in np.unique(goals))
        if voxel_penalty is None and goals in self._navigation_cache:
            return self._navigation_cache[goals]
        half_penalties = (0.5 * voxel_penalty).tolist() if voxel_penalty is not None else None
        distances = np.full(len(self.positions), np.inf)
        distances[list(goals)] = 0
        queue = [(0.0, int(goal)) for goal in goals]
        action_lengths = self.action_lengths.tolist()
        neighbors = self.adjacent.tolist()
        while queue:
            distance, voxel = heappop(queue)
            if distance > distances[voxel]:
                continue
            penalty_here = half_penalties[voxel] if half_penalties is not None else 0.0
            for action, dest in enumerate(neighbors[voxel]):
                if action == 0 or dest < 0:
                    continue
                multiplier = 1.0 + penalty_here + half_penalties[dest] if half_penalties is not None else 1.0
                candidate = distance + action_lengths[action] * multiplier
                if candidate < distances[dest]:
                    distances[dest] = candidate
                    heappush(queue, (candidate, dest))
        if half_penalties is None:
            self._navigation_cache[goals] = distances
        return distances
