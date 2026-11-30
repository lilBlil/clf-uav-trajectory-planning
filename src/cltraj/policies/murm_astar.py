"""Priority-ordered MURM-A* search adapted to the shared communication/localization cost."""

from heapq import heappop, heappush
from time import perf_counter

import numpy as np


class MURMAStar:
    def __init__(self, environment, expansion_cap):
        if expansion_cap < 1 or environment.arrival_guard is None:
            raise ValueError("MURM-A* requires a positive expansion cap and the shared arrival guard")
        self.environment = environment
        self.expansion_cap = expansion_cap
        self.positions = None
        self.index = 0
        self.statistics = {
            "initial_search_success": False, "initial_search_seconds": 0.0,
            "search_seconds": 0.0, "replans": 0, "expanded_nodes": 0,
            "search_failures": [], "search_fallback_steps": 0,
        }

    def _route(self, agent, reserved, active, reserved_agents, horizon):
        env = self.environment
        geometry = env.geometry
        points = geometry.positions
        other_positions = points[reserved[:, reserved_agents]]
        distances = env.navigation[agent]
        maximum_edge = geometry.action_lengths.max()
        steps = np.ceil(np.maximum(0, distances - geometry.tolerance) / maximum_edge)
        minimum_cost = np.r_[0, np.cumsum(active.sum(axis=1) / env.agent_count)]
        goals = env.goal_sets[agent]
        goal_points = points[goals][:, None, None, :]
        hold_clearance = env.safety.segment_clearance(
            goal_points, goal_points, other_positions[:-1], other_positions[1:],
        )
        hold_safe = np.ones((len(goals), horizon + 1), dtype=bool)
        clear = (hold_clearance >= env.safety.threshold).all(axis=-1)
        hold_safe[:, :-1] = np.logical_and.accumulate(clear[:, ::-1], axis=1)[:, ::-1]
        goal_rows = {int(voxel): index for index, voxel in enumerate(goals)}

        start = (0, int(reserved[0, agent]))
        if steps[start[1]] > horizon:
            return None, 0, "no_feasible_route"
        queue = [(minimum_cost[int(steps[start[1]])], 0.0, *start)]
        best, parents = {start: 0.0}, {start: None}
        expanded = 0
        while queue and expanded < self.expansion_cap:
            _, cost, cycle, voxel = heappop(queue)
            key = (cycle, voxel)
            if cost != best[key]:
                continue
            expanded += 1
            if voxel in goal_rows:
                if hold_safe[goal_rows[voxel], cycle]:
                    route = []
                    while key is not None:
                        route.append(key[1])
                        key = parents[key]
                    return route[::-1], expanded, None
                continue
            if cycle == horizon:
                continue
            destinations = geometry.adjacent[voxel]
            destinations = destinations[destinations >= 0]
            destinations = destinations[steps[destinations] <= horizon - cycle - 1]
            clearance = env.safety.segment_clearance(
                points[voxel], points[destinations, None], other_positions[cycle], other_positions[cycle + 1],
            )
            destinations = destinations[(clearance >= env.safety.threshold).all(axis=1)]
            if not len(destinations):
                continue
            endpoints = np.broadcast_to(reserved[cycle + 1], (len(destinations), env.agent_count)).copy()
            endpoints[:, agent] = destinations
            _, _, _, edge_costs = env.evaluate_endpoints(endpoints, active[cycle])
            for destination, edge_cost in zip(destinations.tolist(), edge_costs.tolist(), strict=True):
                successor = (cycle + 1, destination)
                value = cost + edge_cost
                if value < best.get(successor, np.inf):
                    best[successor], parents[successor] = value, (cycle, voxel)
                    arrival = successor[0] + int(steps[destination])
                    heuristic = minimum_cost[arrival] - minimum_cost[successor[0]]
                    heappush(queue, (value + heuristic, value, *successor))
        return None, expanded, "expansion_cap" if queue else "no_feasible_route"

    def _plan(self, state):
        horizon = state.arrival.remaining
        fleet = len(state.voxels)
        positions = np.broadcast_to(state.voxels, (horizon + 1, fleet)).copy()
        active = np.broadcast_to(state.active, (horizon, fleet)).copy()
        reserved_agents = ~state.active.copy()
        finish = 0
        for agent in np.flatnonzero(state.active):
            route, expanded, reason = self._route(agent, positions, active, reserved_agents, horizon)
            self.statistics["expanded_nodes"] += expanded
            if route is None:
                self.statistics["search_failures"].append({
                    "reason": reason, "uav_id": self.environment.config.tasks[agent]["uav_id"],
                    "remaining_cycles": horizon,
                })
                return None
            positions[:len(route), agent] = route
            positions[len(route):, agent] = route[-1]
            active[len(route) - 1:, agent] = False
            reserved_agents[agent] = True
            finish = max(finish, len(route) - 1)
        return positions[:finish + 1]

    def _rebuild(self, state):
        start = perf_counter()
        self.positions = self._plan(state)
        self.index = 0
        elapsed = perf_counter() - start
        self.statistics["search_seconds"] += elapsed
        return elapsed

    def prepare(self):
        self.statistics["initial_search_seconds"] = self._rebuild(self.environment.snapshot())
        self.statistics["initial_search_success"] = self.positions is not None

    def __call__(self, observation):
        state = self.environment.snapshot()
        if self.positions is not None and (self.index >= len(self.positions) - 1
                                          or not np.array_equal(state.voxels, self.positions[self.index])):
            self.statistics["replans"] += 1
            self._rebuild(state)
        if self.positions is None:
            self.statistics["search_fallback_steps"] += 1
            return np.asarray(state.arrival.actions[0], dtype=np.int64)
        self.index += 1
        matches = self.environment.geometry.adjacent[state.voxels] == self.positions[self.index, :, None]
        if not matches.any(axis=1).all():
            raise RuntimeError("MURM-A* plan contains a move outside the shared graph")
        return matches.argmax(axis=1)
