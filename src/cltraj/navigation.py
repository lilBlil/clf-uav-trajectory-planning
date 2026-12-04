"""Maintain a continuously safe route to all goals for the shared arrival guard."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .safety import SafetyResult


@dataclass(frozen=True)
class ArrivalPlan:
    remaining: int
    actions: tuple[tuple[int, ...], ...]


class ArrivalGuard:
    def __init__(self, geometry, safety, navigation, horizon):
        self.geometry = geometry
        self.safety = safety
        self.navigation = navigation
        self.agents = np.arange(len(navigation))
        self.horizon = horizon
        self._track = lru_cache(maxsize=2048)(self._individual_track)
        self._plan = lru_cache(maxsize=1024)(self._completion_plan)

    def initial_plan(self, initial):
        actions = self._plan(tuple(initial))
        if actions is None or len(actions) > self.horizon:
            raise ValueError("Arrival guard requires a safe geometric route within the configured horizon")
        return ArrivalPlan(self.horizon, actions)

    def certify_route(self, positions, start, remaining):
        """Accept a complete legal route as the shared safe continuation."""
        positions = np.asarray(positions)
        if (positions.ndim != 2 or positions.shape[1] != len(self.agents) or not len(positions)
                or len(positions) - 1 > remaining or not np.issubdtype(positions.dtype, np.integer)
                or np.any((positions < 0) | (positions >= len(self.geometry.adjacent)))
                or not np.array_equal(positions[0], start)):
            return None
        adjacent = self.geometry.adjacent
        arrived = self.navigation[self.agents, positions] == 0
        moves = positions[1:] != positions[:-1]
        matches = adjacent[positions[:-1]] == positions[1:, :, None]
        if (not arrived[-1].all() or not (adjacent[positions, 0] >= 0).all()
                or np.any(arrived[:-1] & moves) or not matches.any(axis=-1).all()
                or not self.safety.trajectory_safe(positions)):
            return None
        steps = int(np.flatnonzero(arrived.all(axis=1))[0])
        actions = matches[:steps].argmax(axis=-1)
        return ArrivalPlan(remaining, tuple(map(tuple, actions)))

    def _candidates(self, voxels):
        destinations = self.geometry.adjacent[voxels]
        distance = self.navigation[self.agents[:, None], np.maximum(destinations, 0)]
        return np.where(destinations >= 0, distance, np.inf).argmin(axis=1)

    def _individual_track(self, agent, start):
        actions, points = [], [start]
        while self.navigation[agent, points[-1]] > 0 and len(actions) < self.horizon:
            destinations = self.geometry.adjacent[points[-1]]
            distances = self.navigation[agent, np.maximum(destinations, 0)]
            action = np.where(destinations >= 0, distances, np.inf).argmin()
            actions.append(action)
            points.append(destinations[action])
        if self.navigation[agent, points[-1]] > 0:
            return None
        return np.asarray(actions), np.asarray(points)

    def _completion_plan(self, start):
        tracks = [self._track(agent, voxel) for agent, voxel in enumerate(start)]
        if any(track is None for track in tracks):
            return None
        steps = max(len(actions) for actions, _ in tracks)
        if steps == 0:
            return ()
        actions = np.zeros((steps, len(tracks)), dtype=int)
        positions = np.empty((steps + 1, len(tracks)), dtype=int)
        for agent, (moves, points) in enumerate(tracks):
            actions[:len(moves), agent] = moves
            positions[:len(points), agent] = points
            positions[len(points):, agent] = points[-1]
        if self.safety.trajectory_safe(positions):
            return tuple(map(tuple, actions))

        # Resolve conflicts with the same continuous-distance shield used at execution.
        voxels = np.asarray(start)
        plan = []
        for _ in range(self.horizon):
            result = self.safety.apply(voxels, self._candidates(voxels))
            if np.array_equal(result.destinations, voxels):
                return None
            plan.append(tuple(result.actions))
            voxels = result.destinations
            if not (self.navigation[self.agents, voxels] > 0).any():
                return tuple(plan)
        return None

    def simulate(self, voxels, proposal, plan):
        if not plan.actions or plan.remaining < 1:
            raise RuntimeError("An active navigation state must have a completion plan")
        planned, rest = plan.actions[0], plan.actions[1:]
        remaining = plan.remaining - 1
        if np.array_equal(proposal.actions, planned):
            return proposal, False, ArrivalPlan(remaining, rest)

        if not proposal.actions.any() and len(plan.actions) <= remaining:
            return proposal, False, ArrivalPlan(remaining, plan.actions)
        if proposal.actions.any():
            alternative = self._plan(tuple(proposal.destinations))
            if alternative is not None and len(alternative) <= remaining:
                return proposal, False, ArrivalPlan(remaining, alternative)

        fallback = self.safety.apply(voxels, np.asarray(planned, dtype=int))
        if fallback.intervention.any():
            raise RuntimeError("Stored completion plan failed its safety check")
        result = SafetyResult(fallback.actions, fallback.destinations, proposal.intervention,
                              fallback.min_separation_m)
        return result, True, ArrivalPlan(remaining, rest)
