"""Priority-ordered MURM-A* search adapted to the shared communication/localization cost."""

from heapq import heappop, heappush
from time import perf_counter

import numpy as np


class MURMAStar:
    def __init__(self, environment, expansion_cap, *, peb_trigger=None):
        if expansion_cap < 1 or environment.arrival_guard is None:
            raise ValueError("MURM-A* requires a positive expansion cap and the shared arrival guard")
        self.environment = environment
        self.expansion_cap = expansion_cap
        self.peb_trigger = peb_trigger
        self.positions = None
        self.index = 0
        self._solo_cost = None
        self._goal_bounds = {}
        self.statistics = {
            "initial_search_success": False, "initial_search_seconds": 0.0,
            "search_seconds": 0.0, "replans": 0, "expanded_nodes": 0,
            "search_failures": [], "search_fallback_steps": 0,
            "registered_arrival_routes": 0,
        }

    def _goal_lower_bounds(self, agent):
        """Minimum hops and solo service cost to the goal, ignoring reservations."""
        if agent in self._goal_bounds:
            return self._goal_bounds[agent]
        env = self.environment
        adjacent = env.geometry.adjacent
        if self._solo_cost is None:
            voxels = np.flatnonzero(adjacent[:, 0] >= 0)
            offline = env.world.offline
            rates = env.radio.preview(offline.gains[voxels], -1, np.zeros(env.radio.station_count, dtype=int))
            scores = env.fingerprint.normalize(rates, offline.peb_m[voxels])
            self._solo_cost = np.full(len(adjacent), np.inf)
            self._solo_cost[voxels] = env.agent_costs(scores) / env.agent_count

        goals = env.goal_sets[agent]
        steps = np.full(len(adjacent), np.inf)
        frontier = goals
        depth = 0
        while len(frontier):
            steps[frontier] = depth
            neighbors = adjacent[frontier, 1:].ravel()
            neighbors = neighbors[neighbors >= 0]
            frontier = np.unique(neighbors[np.isinf(steps[neighbors])])
            depth += 1

        costs = np.full(len(adjacent), np.inf)
        costs[goals] = 0
        queue = [(0.0, int(goal)) for goal in goals]
        while queue:
            cost, voxel = heappop(queue)
            if cost != costs[voxel]:
                continue
            # Each reversed edge pays the solo cost at its original destination.
            previous = adjacent[voxel, 1:]
            previous = previous[previous >= 0]
            candidate = cost + self._solo_cost[voxel]
            for source in previous[candidate < costs[previous]].tolist():
                costs[source] = candidate
                heappush(queue, (candidate, source))

        self._goal_bounds[agent] = (steps, costs)
        return steps, costs

    def _route(self, agent, reserved, active, reserved_agents, horizon):
        env = self.environment
        geometry = env.geometry
        points = geometry.positions
        other_positions = points[reserved[:, reserved_agents]]
        steps, solo_costs = self._goal_lower_bounds(agent)
        peers_active = active.copy()
        peers_active[:, agent] = False
        # Removing the planned UAV can only reduce contention for the fixed peers.
        peer_costs = env.planning_cost(reserved[1:], peers_active, self.peb_trigger)
        peer_prefix = np.r_[0, np.cumsum(peer_costs)]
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
        initial_bound = solo_costs[start[1]] + peer_prefix[int(steps[start[1]])]
        queue = [(initial_bound, 0.0, *start)]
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
            edge_costs = env.planning_cost(endpoints, active[cycle], self.peb_trigger)
            for destination, edge_cost in zip(destinations.tolist(), edge_costs.tolist(), strict=True):
                successor = (cycle + 1, destination)
                value = cost + edge_cost
                if value < best.get(successor, np.inf):
                    best[successor], parents[successor] = value, (cycle, voxel)
                    arrival = successor[0] + int(steps[destination])
                    heuristic = solo_costs[destination] + peer_prefix[arrival] - peer_prefix[successor[0]]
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
        if self.positions is not None:
            if self.environment.register_arrival_route(self.positions):
                self.statistics["registered_arrival_routes"] += 1
            else:
                self.statistics["search_failures"].append({"reason": "route_certification"})
                self.positions = None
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
