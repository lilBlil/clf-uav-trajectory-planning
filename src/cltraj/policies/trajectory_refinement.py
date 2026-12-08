"""Refine a counterfactual MAPPO rollout by reoptimizing one UAV's timed path at a time."""

from dataclasses import replace
from time import perf_counter

import numpy as np


class TrajectoryRefinement:
    def __init__(self, environment, actor, sweeps, *, peb_tail=None, joint_quality=False):
        if sweeps < 1 or environment.arrival_guard is None:
            raise ValueError("Trajectory refinement needs a positive sweep budget and the shared arrival guard")
        if joint_quality and (peb_tail is not None or not environment.candidate_fingerprint):
            raise ValueError("Joint quality refinement requires a fingerprint and its own service objective")
        self.environment = environment
        self.actor = actor
        self.sweeps = sweeps
        self.peb_tail = peb_tail
        self.joint_quality = joint_quality
        self.individual_slack_cycles = 2
        self.positions = None
        self.index = 0
        self.statistics = {
            "refinement_seconds": 0.0,
            "refinement_sweeps": 0,
            "refinement_accepted_routes": 0,
            "refinement_transition_edges": 0,
            "refinement_actor_fallback_steps": 0,
            "refinement_actor_seeds": 0,
            "refinement_selected_seed": None,
            "refinement_individual_slack_cycles": self.individual_slack_cycles,
            "registered_arrival_routes": 0,
            "initial_actor_cost": None,
            "initial_actor_cycles": None,
            "refined_plan_cost": None,
        }

    def _actor_rollout(self, initial, hops=None, limit=None):
        env = self.environment
        state = initial
        positions = [state.voxels]
        budget = initial.arrival.remaining if limit is None else limit
        for _ in range(budget):
            if state.terminated:
                break
            observation = env._observe(state)
            actor_observation = observation
            if hops is not None:
                adjacent = env.geometry.adjacent[state.voxels]
                candidate_hops = np.stack([hops[agent][row] for agent, row in enumerate(adjacent)])
                candidate_hops = np.where(observation.action_mask, candidate_hops, np.inf)
                shortest = candidate_hops == candidate_hops.min(axis=1, keepdims=True)
                actor_observation = replace(observation, action_mask=shortest)
            step = env.simulate(state, self.actor(actor_observation), action_mask=observation.action_mask)
            state = step.state
            positions.append(state.voxels)
        return np.stack(positions) if state.terminated else None

    def _remaining_hops(self, goals):
        adjacent = self.environment.geometry.adjacent
        distance = np.full(len(adjacent), len(adjacent), dtype=np.int32)
        distance[goals] = 0
        frontier, hops = goals, 1
        while len(frontier):
            neighbors = adjacent[frontier, 1:].ravel()
            neighbors = neighbors[neighbors >= 0]
            frontier = np.unique(neighbors[distance[neighbors] == len(adjacent)])
            distance[frontier] = hops
            hops += 1
        return distance

    def _active(self, positions):
        env = self.environment
        return env.navigation[env.rows, positions[:-1]] > 0

    def _planning_cost(self, positions, active, peb_trigger):
        if self.joint_quality:
            return self.environment.joint_quality_cost(positions, active)
        return self.environment.planning_cost(positions, active, peb_trigger)

    def _team_cost(self, positions, peb_trigger=None):
        costs = self._planning_cost(positions[1:], self._active(positions), peb_trigger)
        return float(costs.sum())

    def _best_response(self, agent, positions, active, hops, deadline, peb_trigger):
        env = self.environment
        geometry, safety = env.geometry, env.safety
        points = geometry.positions
        peer_indices = env.rows[env.rows != agent]
        peers = points[positions[:, peer_indices]]
        peer_active = active.copy()
        peer_active[:, agent] = False
        peer_cost = self._planning_cost(positions[1:], peer_active, peb_trigger)
        joint_active = peer_active.copy()
        joint_active[:deadline, agent] = True
        goals = env.goal_sets[agent]
        hold_distance = safety.segment_clearance(
            points[goals][:, None, None], points[goals][:, None, None], peers[:-1], peers[1:],
        )
        hold = (hold_distance >= safety.threshold).all(axis=-1)
        hold = np.column_stack((np.logical_and.accumulate(hold[:, ::-1], axis=1)[:, ::-1],
                                np.ones(len(goals), dtype=bool)))
        nodes = [positions[:1, agent]]
        parents = [np.zeros(1, dtype=int)]
        costs = np.zeros(1)
        frontier = np.arange(1)
        best_cost, best_goal = np.inf, None

        for step in range(1, deadline + 1):
            neighbors = geometry.adjacent[nodes[-1][frontier]]
            rows, action = np.nonzero((neighbors >= 0) & (hops[neighbors] <= deadline - step))
            source, destination = frontier[rows], neighbors[rows, action]
            clearances = safety.segment_clearance(
                points[nodes[-1][source], None], points[destination, None], peers[step - 1], peers[step],
            )
            safe = (clearances >= safety.threshold).all(axis=-1)
            if not safe.any():
                break
            source, destination = source[safe], destination[safe]
            self.statistics["refinement_transition_edges"] += len(destination)
            successors, inverse = np.unique(destination, return_inverse=True)

            endpoint = np.broadcast_to(positions[step], (len(successors), env.agent_count)).copy()
            endpoint[:, agent] = successors
            joint_cost = self._planning_cost(endpoint, joint_active[step - 1], peb_trigger)
            # Until arrival the agent is active on every branch, including its last move.
            edge_cost = joint_cost - peer_cost[step - 1]
            path_cost = costs[source] + edge_cost[inverse]
            costs = np.full(len(successors), np.inf)
            np.minimum.at(costs, inverse, path_cost)
            predecessor = np.full(len(successors), len(nodes[-1]), dtype=int)
            np.minimum.at(predecessor, inverse, np.where(path_cost == costs[inverse], source, len(nodes[-1])))
            nodes.append(successors)
            parents.append(predecessor)

            reached = np.flatnonzero(hops[successors] == 0)
            if len(reached):
                goal_rows = np.searchsorted(goals, successors[reached])
                feasible = reached[hold[goal_rows, step]]
                if len(feasible):
                    local_best = feasible[np.argmin(costs[feasible])]
                    if costs[local_best] < best_cost:
                        best_cost, best_goal = costs[local_best], (step, local_best)
            frontier = np.flatnonzero(hops[successors] > 0)
            if not len(frontier):
                break

        if best_goal is None:
            return None
        step, index = best_goal
        route = np.empty(step + 1, dtype=int)
        for layer in range(step, -1, -1):
            route[layer] = nodes[layer][index]
            index = parents[layer][index]
        return route

    def _refine(self, initial, seed, hops, peb_trigger=None):
        env = self.environment
        positions, cost = seed, self._team_cost(seed, peb_trigger)
        deadlines = np.minimum(
            self._active(seed).sum(axis=0) + self.individual_slack_cycles, len(seed) - 1,
        )
        for _ in range(self.sweeps):
            accepted = 0
            for agent in np.flatnonzero(initial.active):
                active = self._active(positions)
                route = self._best_response(agent, positions, active, hops[agent], deadlines[agent], peb_trigger)
                if route is None:
                    continue
                candidate = positions.copy()
                candidate[:len(route), agent] = route
                candidate[len(route):, agent] = route[-1]
                if np.array_equal(candidate[:, agent], positions[:, agent]):
                    continue
                updated_cost = self._team_cost(candidate, peb_trigger)
                if updated_cost >= cost - 1e-9:
                    continue
                if env.arrival_guard.certify_route(candidate, initial.voxels, initial.arrival.remaining) is not None:
                    positions, cost = candidate, updated_cost
                    accepted += 1
            self.statistics["refinement_sweeps"] += 1
            self.statistics["refinement_accepted_routes"] += accepted
            if not accepted:
                break
        return positions, cost

    def _route_metrics(self, positions):
        env = self.environment
        active = self._active(positions)
        service, peb, _, cost = env.evaluate_endpoints(positions[1:], active)
        observed_peb = peb[active]
        last_sample = int(np.ceil(0.95 * (observed_peb.size - 1)))
        tail = np.quantile(observed_peb, 0.95) if np.count_nonzero(np.isfinite(observed_peb)) > last_sample else np.inf
        distances = np.linalg.norm(np.diff(env.geometry.positions[positions], axis=0), axis=-1).sum(axis=0)
        return float(tail), float(service.rate_bps[active].mean()), distances, float(cost.sum())

    def _repair_peb_tail(self, initial, positions, hops):
        # Drop terminal padding so a candidate cannot extend the original team's completion time.
        cycles = np.count_nonzero(self._active(positions).any(axis=1))
        if not cycles:
            return positions
        positions = positions[:cycles + 1]
        reference_peb, reference_rate, reference_distances, reference_cost = self._route_metrics(positions)
        if not np.isfinite(reference_peb) or reference_peb <= 0:
            return positions

        settings = self.peb_tail
        best, best_peb = positions, reference_peb
        trials = []
        for ratio in settings["trigger_ratios"]:
            trigger = reference_peb * ratio
            candidate, _ = self._refine(initial, positions, hops, trigger)
            peb, rate, distances, cost = self._route_metrics(candidate)
            within_budget = (rate >= reference_rate * settings["min_mean_rate_ratio"]
                             and np.all(distances <= reference_distances * settings["max_uav_distance_ratio"])
                             and cost <= reference_cost * settings["max_team_cost_ratio"])
            trials.append({"trigger_m": trigger, "peb_p95_m": peb if np.isfinite(peb) else None,
                           "within_budget": bool(within_budget)})
            if within_budget and peb < best_peb:
                best, best_peb = candidate, peb
        self.statistics.update(pre_tail_peb_p95_m=reference_peb, post_tail_peb_p95_m=best_peb,
                               peb_tail_trials=trials)
        return best

    def prepare(self):
        start = perf_counter()
        env = self.environment
        initial = env.snapshot()
        self.positions = None
        self.index = 0
        seed = self._actor_rollout(initial)
        if seed is None:
            self.statistics["refinement_seconds"] = perf_counter() - start
            return
        self.statistics["initial_actor_cost"] = self._team_cost(seed)
        self.statistics["initial_actor_cycles"] = len(seed) - 1
        hops = np.stack([self._remaining_hops(goals) for goals in env.goal_sets])
        shortest_seed = self._actor_rollout(initial, hops, len(seed) - 1) if self.joint_quality else None
        self.statistics["refinement_actor_seeds"] = 1
        self.statistics["refinement_selected_seed"] = "navigation_distance"
        if self.joint_quality and shortest_seed is not None and len(seed) - 1 > 2 * (len(shortest_seed) - 1):
            seed = shortest_seed
            self.statistics["refinement_selected_seed"] = "remaining_hops"
        positions, cost = self._refine(initial, seed, hops)
        if not self.joint_quality:
            shortest_seed = self._actor_rollout(initial, hops, len(seed) - 1)
        if shortest_seed is not None and not np.array_equal(shortest_seed, seed):
            self.statistics["refinement_actor_seeds"] += 1
            alternative, alternative_cost = self._refine(initial, shortest_seed, hops)
            if alternative_cost < cost - 1e-9:
                positions, cost = alternative, alternative_cost
                self.statistics["refinement_selected_seed"] = "remaining_hops"
        if self.peb_tail is not None:
            positions = self._repair_peb_tail(initial, positions, hops)
            cost = self._team_cost(positions)
        if env.register_arrival_route(positions):
            self.positions = positions
            self.statistics["registered_arrival_routes"] += 1
        self.statistics["refined_plan_cost"] = cost
        self.statistics["refinement_seconds"] = perf_counter() - start

    def __call__(self, observation):
        voxels = self.environment.snapshot().voxels
        if self.positions is not None and self.index + 1 < len(self.positions):
            if np.array_equal(voxels, self.positions[self.index]):
                self.index += 1
                matches = self.environment.geometry.adjacent[voxels] == self.positions[self.index, :, None]
                return matches.argmax(axis=1)
            self.positions = None
        self.statistics["refinement_actor_fallback_steps"] += 1
        return self.actor(observation)
