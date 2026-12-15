"""Maintain a continuously safe route to all goals for the shared arrival guard."""

from collections import OrderedDict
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
        self._track = lru_cache(maxsize=8192)(self._individual_track)
        self._greedy_action = lru_cache(maxsize=16384)(self._individual_action)
        self._plan = lru_cache(maxsize=1024)(self._completion_plan)
        self._pair_safe = lru_cache(maxsize=65536)(self._greedy_pair_safe)
        self._agent_pairs = tuple(zip(map(int, safety.left), map(int, safety.right), strict=True))
        self._branch_lengths = OrderedDict()
        self._shielded_lengths = OrderedDict()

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

    def _individual_action(self, agent, voxel):
        destinations = self.geometry.adjacent[voxel]
        distances = self.navigation[agent, np.maximum(destinations, 0)]
        return np.where(destinations >= 0, distances, np.inf).argmin()

    def _individual_track(self, agent, start):
        actions, points = [], [start]
        while self.navigation[agent, points[-1]] > 0 and len(actions) < self.horizon:
            action = self._greedy_action(agent, points[-1])
            actions.append(action)
            points.append(self.geometry.adjacent[points[-1], action])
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

    def _greedy_pair_safe(self, first, second, first_start, second_start):
        first_points = self._track(first, first_start)[1]
        second_points = self._track(second, second_start)[1]
        time = np.arange(max(2, len(first_points), len(second_points)))
        positions = self.geometry.positions
        left = positions[first_points[np.minimum(time, len(first_points) - 1)]]
        right = positions[second_points[np.minimum(time, len(second_points) - 1)]]
        clearance = self.safety.segment_clearance(left[:-1], left[1:], right[:-1], right[1:])
        return not np.any(clearance < self.safety.threshold)

    def _batch_completion_lengths(self, starts):
        keys = [tuple(map(int, start)) for start in starts]
        missing = [key for key in dict.fromkeys(keys) if key not in self._branch_lengths]
        for start in missing:
            tracks = [self._track(agent, voxel) for agent, voxel in enumerate(start)]
            if any(track is None for track in tracks):
                length = -1
            elif all(self._pair_safe(a, b, start[a], start[b]) for a, b in self._agent_pairs):
                length = max(len(track[0]) for track in tracks)
            else:
                length = self._shielded_length(start)
            self._branch_lengths[start] = length

        result = np.asarray([self._branch_lengths[key] for key in keys])
        # Cache only the length needed for branch acceptance, with bounded memory per task.
        for _ in range(max(0, len(self._branch_lengths) - 65536)):
            self._branch_lengths.popitem(last=False)
        return result

    def _shielded_length(self, start):
        """Reuse suffix lengths of the deterministic safety-shielded greedy path."""
        path = []
        seen = set()
        current = start
        tail = self._shielded_lengths.get(current)
        while tail is None and len(path) < self.horizon:
            path.append(current)
            seen.add(current)
            voxels = np.asarray(current)
            actions = np.asarray([self._greedy_action(agent, voxel) for agent, voxel in enumerate(current)])
            following = self.safety.apply(voxels, actions).destinations
            current = tuple(map(int, following))
            if not (self.navigation[self.agents, following] > 0).any():
                tail = 0
            elif current in seen:
                tail = -1
            else:
                tail = self._shielded_lengths.get(current)

        if tail is None:
            self._shielded_lengths[start] = -1
        else:
            for voxel_tuple in reversed(path):
                tail = tail + 1 if 0 <= tail < self.horizon else -1
                self._shielded_lengths[voxel_tuple] = tail
        length = self._shielded_lengths[start]
        for _ in range(max(0, len(self._shielded_lengths) - 65536)):
            self._shielded_lengths.popitem(last=False)
        return length

    def counterfactual_destinations(self, voxels, proposals, plan):
        """Apply the same completion check when only successor endpoints are needed."""
        if not plan.actions or plan.remaining < 1:
            raise RuntimeError("An active navigation state must have a completion plan")
        actions = np.stack([proposal.actions for proposal in proposals])
        destinations = np.stack([proposal.destinations for proposal in proposals])
        planned = np.asarray(plan.actions[0])
        remaining = plan.remaining - 1
        moves = actions.any(axis=-1)
        accepted = (actions == planned).all(axis=-1) | (~moves & (len(plan.actions) <= remaining))
        unresolved = np.flatnonzero(moves & ~accepted)
        if len(unresolved):
            lengths = self._batch_completion_lengths(destinations[unresolved])
            accepted[unresolved] = (lengths >= 0) & (lengths <= remaining)
        if not accepted.all():
            fallback = self.safety.apply(voxels, planned)
            if fallback.intervention.any():
                raise RuntimeError("Stored completion plan failed its safety check")
            destinations[~accepted] = fallback.destinations
        return destinations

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
