"""Generate and compare two service-aware routes for the fixed station-count case."""

import gzip
import json
from time import perf_counter

import numpy as np

from cltraj.env import Environment
from cltraj.policies.trajectory_refinement import TrajectoryRefinement
from cltraj.records import record_policy_rollout, write_json


class ServiceRefinement(TrajectoryRefinement):
    def __init__(self, environment, actor, limits, *, improve_waypoints=False):
        super().__init__(environment, actor, limits["sweeps"], joint_quality=True)
        self.limits = limits
        self.improve_waypoints = improve_waypoints

    def _planning_cost(self, positions, active, peb_trigger):
        env = self.environment
        intensity = env.world.offline.peb_m[positions] / (2 * env.config["fingerprint"]["required_peb_m"])
        finite_excess = np.where(np.isfinite(intensity), np.maximum(intensity - 1, 0), 0)
        return super()._planning_cost(positions, active, peb_trigger) + env.weights[1] * (
            np.where(active, finite_excess, 0).mean(axis=-1))

    def prepare(self):
        started = perf_counter()
        super().prepare()
        if self.improve_waypoints and self.positions is not None:
            candidate = self._improve_waypoints(self.positions)
            if self.environment.register_arrival_route(candidate):
                self.positions = candidate
                self.statistics["refined_plan_cost"] = self._team_cost(candidate)
        self.statistics["refinement_seconds"] = perf_counter() - started

    def _improve_waypoints(self, positions):
        route = positions.copy()
        env = self.environment
        active = self._active(route)
        points = env.geometry.positions
        adjacent = env.geometry.adjacent
        service, peb, _, costs = env.evaluate_endpoints(route[1:], active)
        settings = self.limits
        limits = env.config["fingerprint"]
        minimum_rate = service.rate_bps[active].sum() * settings["min_mean_rate_ratio"]
        maximum_cost = costs.sum() * settings["max_team_cost_ratio"]
        length = np.linalg.norm(np.diff(points[route], axis=0), axis=-1).sum(axis=0)
        maximum_length = length * settings["max_uav_distance_ratio"]
        rates = service.rate_bps.copy()
        changes = 0
        for _ in range(self.sweeps):
            for step in range(1, len(route) - 1):
                for agent in np.flatnonzero(active[step]):
                    peers = env.rows[env.rows != agent]
                    prev, current, following = route[step - 1:step + 2, agent]
                    successors = adjacent[prev]
                    candidates = successors[(successors >= 0) & np.isin(successors, adjacent[following])]
                    candidates = candidates[env.navigation[agent, candidates] > 0]
                    old_peb = peb[step - 1, agent]
                    if np.isfinite(old_peb):
                        mean_limit = old_peb
                    else:
                        finite_peb = peb[active & np.isfinite(peb)]
                        mean_limit = finite_peb.mean() if finite_peb.size else limits["required_peb_m"]
                    candidates = candidates[env.world.offline.peb_m[candidates] < mean_limit - 1e-10]
                    if not len(candidates):
                        continue

                    points_at_candidates = points[candidates][:, None, :]
                    clearance_in = env.safety.segment_clearance(points[prev], points_at_candidates,
                                                                points[route[step - 1, peers]], points[route[step, peers]])
                    clearance_out = env.safety.segment_clearance(points_at_candidates, points[following],
                                                                 points[route[step, peers]], points[route[step + 1, peers]])
                    safe = (np.minimum(clearance_in, clearance_out) >= env.safety.threshold).all(axis=-1)
                    candidates = candidates[safe]
                    if not len(candidates):
                        continue
                    local_length = (np.linalg.norm(points[candidates] - points[prev], axis=-1)
                                    + np.linalg.norm(points[following] - points[candidates], axis=-1))
                    original_length = np.linalg.norm(points[current] - points[prev]) + np.linalg.norm(points[following] - points[current])
                    added_length = local_length - original_length
                    endpoints = np.broadcast_to(route[step], (len(candidates), len(env.rows))).copy()
                    endpoints[:, agent] = candidates
                    users = active[step - 1]
                    proposal_service, proposal_peb, _, proposal_cost = env.evaluate_endpoints(endpoints, users)
                    candidate_rates = proposal_service.rate_bps
                    previously_served = users & (rates[step - 1] >= limits["required_rate_bps"])
                    retains_service = (candidate_rates[:, previously_served] >= limits["required_rate_bps"]).all(axis=1)
                    added_rate = (candidate_rates[:, users] - rates[step - 1, users]).sum(axis=1)
                    accepted = (retains_service & (rates[active].sum() + added_rate >= minimum_rate - 1e-9)
                                & (length[agent] + added_length <= maximum_length[agent] + 1e-9)
                                & (costs.sum() - costs[step - 1] + proposal_cost <= maximum_cost + 1e-9))
                    options = np.flatnonzero(accepted)
                    if not options.size:
                        continue
                    best = options[np.argmin(proposal_peb[options, agent])]
                    route[step, agent] = candidates[best]
                    length[agent] += added_length[best]
                    rates[step - 1] = candidate_rates[best]
                    peb[step - 1] = proposal_peb[best]
                    costs[step - 1] = proposal_cost[best]
                    changes += 1
        self.statistics["accepted_peb_waypoint_changes"] = changes
        return route


def replay_score(path, environment, limits):
    geometry = environment.geometry
    with gzip.open(path / "evaluation_steps.jsonl.gz", "rt", encoding="utf-8") as stream:
        steps = [json.loads(line) for line in stream]
    positions = np.array([[geometry.voxel_id(point, require_center=True) for point in row["position_m"]] for row in steps])
    active = np.asarray([row["active_before"] for row in steps])
    planner = ServiceRefinement(environment, None, limits)
    return float(planner._planning_cost(positions, active, None).sum())


def accepts(original, candidate, case, original_score, candidate_score):
    limits = case.experiment["protocol"]["trajectory_refinement"]
    epsilon = 1e-9
    return (candidate["all_arrived"] and candidate["min_separation_m"] >= case["motion"]["min_separation_m"] - epsilon
            and candidate["mission_time_s"] <= original["mission_time_s"]
            and candidate_score < original_score - epsilon
            and candidate["objective_cost_observed"] <= original["objective_cost_observed"] * limits["max_team_cost_ratio"]
            and candidate["mean_rate_mbps"] >= original["mean_rate_mbps"] * limits["min_mean_rate_ratio"]
            and np.all(np.asarray(candidate["uav_path_length_m"]) <= np.asarray(original["uav_path_length_m"])
                       * limits["max_uav_distance_ratio"] + epsilon)
            and candidate["localization_availability"] >= original["localization_availability"] - epsilon
            and candidate["peb_service_pass_rate"] >= original["peb_service_pass_rate"] - epsilon
            and candidate["joint_service_pass_rate"] > original["joint_service_pass_rate"] + epsilon)


def refine_replay(case, world, actor, original_path, output, original):
    limits = case.experiment["protocol"]["trajectory_refinement"]
    environment = Environment(case, world)
    original_score = replay_score(original_path, environment, limits)
    trials = {}
    for name, improve_waypoints in (("service", False), ("service-with-waypoints", True)):
        path = output / name
        path.mkdir(parents=True, exist_ok=True)
        planner = ServiceRefinement(environment, actor.act, limits, improve_waypoints=improve_waypoints)
        row = record_policy_rollout(case, environment, planner, path, prepare=planner.prepare)
        row.update(planner.statistics)
        row.update({key: original[key] for key in ("task", "layout", "station_count", "method")})
        write_json(path / "metrics.json", row)
        score = replay_score(path, environment, limits)
        trials[name] = {"joint_service_objective": score, "admissible": bool(accepts(original, row, case, original_score, score)),
                        "mean_finite_peb_m": row["mean_finite_peb_m"], "joint_service_pass_rate": row["joint_service_pass_rate"],
                        "mean_rate_mbps": row["mean_rate_mbps"]}
    accepted = [name for name, trial in trials.items() if trial["admissible"]]
    selected = min(accepted, key=lambda name: (-trials[name]["joint_service_pass_rate"], trials[name]["mean_finite_peb_m"],
                                               -trials[name]["mean_rate_mbps"])) if accepted else "original"
    return {"selected": selected, "original_joint_service_objective": original_score, "trials": trials}
