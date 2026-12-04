"""统计指纹预览误差、任务完成、通信定位服务及消融结果。"""

from time import perf_counter

import numpy as np


def transition_record(transition, station_ids):
    return {
        "position_m": transition.positions_m.tolist(),
        "candidate_actions": transition.candidate_actions.tolist(),
        "executed_actions": transition.safety.actions.tolist(),
        "safety_intervention": transition.safety.intervention.tolist(),
        "navigation_fallback": transition.navigation_fallback,
        "min_separation_m": _finite(transition.safety.min_separation_m),
        "active_before": transition.active_before.tolist(),
        "arrived": transition.arrived.tolist(),
        "association": [station_ids[i] if i >= 0 else None for i in transition.radio.association],
        "load": transition.radio.load.tolist(),
        "interference_w": transition.radio.interference_w.tolist(),
        "sinr": transition.radio.sinr.tolist(),
        "rate_bps": transition.radio.rate_bps.tolist(),
        "peb_m": [_finite(value) for value in transition.peb_m],
        "fingerprint": transition.actual_fingerprint.tolist(),
        "reward": transition.reward,
        "terminated": transition.terminated,
    }


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def evaluate_policy(config, environment, policy, *, max_steps=None, on_step=None, prepare=None):
    cap = config["training"]["episode_step_cap"] if max_steps is None else max_steps
    if cap <= 0:
        raise ValueError("Evaluation requires a positive step cap")
    observation = environment.reset()
    if prepare is not None:
        prepare()
    arrivals = [None if active else 0 for active in observation.active]
    elapsed, total_reward, min_separation = 0, 0.0, np.inf
    navigation_fallbacks, saturated_samples = 0, 0
    previous = environment.geometry.positions[environment.voxels]
    path_length = np.zeros(len(observation.active))
    active_cycles = np.zeros(len(observation.active), dtype=int)
    rate_pass_cycles = np.zeros_like(active_cycles)
    finite_peb_cycles = np.zeros_like(active_cycles)
    peb_pass_cycles = np.zeros_like(active_cycles)
    co_served_cycles = np.zeros_like(active_cycles)
    handovers = np.zeros_like(active_cycles)
    previous_station = np.full_like(active_cycles, -1)
    data_airtime = np.zeros(len(observation.active))
    rate_streak = np.zeros_like(active_cycles)
    peb_streak = np.zeros_like(active_cycles)
    longest_rate = np.zeros_like(active_cycles)
    longest_peb = np.zeros_like(active_cycles)
    settings, timing = config["fingerprint"], config["timing"]
    rates, pebs, interventions, decision_seconds = [], [], [], []
    while elapsed < cap and not observation.terminated:
        observe_seconds = environment.observation_seconds
        started = perf_counter()
        actions = policy(observation)
        policy_seconds = perf_counter() - started
        transition = environment.step(actions)
        decision_seconds.append(observe_seconds + policy_seconds + transition.motion_control_seconds)
        observation = transition.observation
        elapsed += 1
        navigation_fallbacks += transition.navigation_fallback
        path_length += np.linalg.norm(transition.positions_m - previous, axis=1)
        previous = transition.positions_m
        for agent in np.flatnonzero(transition.arrived):
            arrivals[agent] = elapsed
        active = transition.active_before
        station = transition.radio.association
        connected = active & (station >= 0)
        saturated_samples += int((connected & (transition.radio.sinr >= environment.radio.data_sinr_saturation)).sum())
        load = transition.radio.load[np.maximum(station, 0)]
        active_cycles += active
        rate_pass_cycles += active & (transition.radio.rate_bps >= settings["required_rate_bps"])
        finite_peb_cycles += active & np.isfinite(transition.peb_m)
        peb_pass_cycles += active & (transition.peb_m <= settings["required_peb_m"])
        rate_streak = np.where(active & (transition.radio.rate_bps < settings["required_rate_bps"]), rate_streak + 1, 0)
        peb_streak = np.where(active & (transition.peb_m > settings["required_peb_m"]), peb_streak + 1, 0)
        longest_rate = np.maximum(longest_rate, rate_streak)
        longest_peb = np.maximum(longest_peb, peb_streak)
        co_served_cycles += connected & (load >= 2)
        handovers += connected & (previous_station >= 0) & (station != previous_station)
        previous_station = station
        data_airtime += connected * timing["data_s"] / np.maximum(load, 1)
        rates.extend(transition.radio.rate_bps[active])
        pebs.extend(transition.peb_m[active])
        interventions.extend(transition.safety.intervention[active])
        min_separation = min(min_separation, transition.safety.min_separation_m)
        total_reward += transition.reward
        if on_step is not None:
            on_step(elapsed, transition, elapsed == cap and not observation.terminated)

    rates, pebs = np.asarray(rates), np.asarray(pebs)
    finite_pebs = pebs[np.isfinite(pebs)]
    rate_pass = rates >= settings["required_rate_bps"]
    peb_pass = pebs <= settings["required_peb_m"]
    decision_seconds = np.asarray(decision_seconds)
    cycle = timing["cycle_s"]
    return {
        "all_arrived": observation.terminated,
        "truncated": not observation.terminated,
        "task_completion_rate": sum(step is not None for step in arrivals) / len(arrivals),
        "mission_time_s": elapsed * cycle if observation.terminated else None,
        "observed_time_s": elapsed * cycle,
        "uav_completion_time_s": [None if step is None else step * cycle for step in arrivals],
        "uav_path_length_m": path_length.tolist(),
        "mean_uav_path_length_m": float(path_length.mean()),
        "joint_steps": elapsed,
        "active_uav_steps": len(rates),
        "uav_active_cycles": active_cycles.tolist(),
        "uav_rate_pass_cycles": rate_pass_cycles.tolist(),
        "uav_finite_peb_cycles": finite_peb_cycles.tolist(),
        "uav_peb_pass_cycles": peb_pass_cycles.tolist(),
        "uav_rate_outage_s": ((active_cycles - rate_pass_cycles) * cycle).tolist(),
        "uav_peb_outage_s": ((active_cycles - peb_pass_cycles) * cycle).tolist(),
        "uav_longest_rate_outage_s": (longest_rate * cycle).tolist(),
        "uav_longest_peb_outage_s": (longest_peb * cycle).tolist(),
        "worst_uav_rate_outage_s": float((active_cycles - rate_pass_cycles).max() * cycle),
        "worst_uav_peb_outage_s": float((active_cycles - peb_pass_cycles).max() * cycle),
        "longest_rate_outage_s": float(longest_rate.max() * cycle),
        "longest_peb_outage_s": float(longest_peb.max() * cycle),
        "uav_co_served_cycles": co_served_cycles.tolist(),
        "uav_serving_station_switches": handovers.tolist(),
        "uav_data_airtime_s": data_airtime.tolist(),
        "uav_finite_peb_prs_window_s": (finite_peb_cycles * timing["positioning_s"]).tolist(),
        "objective_cost_observed": -total_reward,
        "mean_rate_mbps": _mean(rates / 1e6),
        "min_rate_mbps": float(rates.min() / 1e6) if len(rates) else None,
        "rate_p05_mbps": float(np.quantile(rates, 0.05) / 1e6) if len(rates) else None,
        "rate_saturation_fraction": saturated_samples / len(rates) if len(rates) else None,
        "localization_availability": _mean(np.isfinite(pebs)),
        "mean_finite_peb_m": _mean(finite_pebs),
        "median_finite_peb_m": float(np.median(finite_pebs)) if len(finite_pebs) else None,
        "peb_p95_m": float(np.quantile(finite_pebs, 0.95)) if len(finite_pebs) else None,
        "finite_peb_samples": len(finite_pebs),
        "localization_unavailable_rate": _mean(~np.isfinite(pebs)),
        "rate_service_pass_rate": _mean(rate_pass),
        "peb_service_pass_rate": _mean(peb_pass),
        "joint_service_pass_rate": _mean(rate_pass & peb_pass),
        "safety_intervention_rate": _mean(interventions),
        "navigation_fallback_steps": navigation_fallbacks,
        "navigation_fallback_rate": navigation_fallbacks / elapsed if elapsed else 0,
        "min_separation_m": _finite(min_separation),
        "mean_decision_seconds": _mean(decision_seconds),
        "p95_decision_seconds": float(np.quantile(decision_seconds, 0.95)) if elapsed else None,
        "decision_budget_exceeded_rate": _mean(decision_seconds > timing["control_compute_budget_s"]),
    }


def _false_pass(predicted_pass, reference_pass):
    tests = int(predicted_pass.sum())
    failures = int((predicted_pass & ~reference_pass).sum())
    return {"prediction_pass_samples": tests, "false_pass_samples": failures,
            "false_pass_rate": failures / tests if tests else None}


def _boundary_voxels(world):
    """Use face-adjacent LoS changes to find samples near a shadow boundary."""
    geometry, los = world.geometry, world.offline.los
    boundary = np.zeros(len(los), dtype=bool)
    for action in np.flatnonzero(np.abs(geometry.offsets).sum(axis=1) == 1):
        adjacent = geometry.adjacent[:, action]
        valid = np.flatnonzero(adjacent >= 0)
        boundary[valid] |= (los[valid] != los[adjacent[valid]]).any(axis=1)
    return boundary


def _spatial_validation(config, world, rng, samples):
    geometry, radio, offline = world.geometry, world.radio, world.offline
    other_tasks = config.tasks[1:]
    others = [geometry.voxel_id(task["start_m"], require_center=True) for task in other_tasks]
    other_active = np.asarray([task["start_m"] != task["goal_m"] for task in other_tasks], dtype=bool)
    other_association = radio.associate(offline.gains[others], other_active)
    reference_load = radio.loads(other_association)
    room = np.ones(len(geometry.positions), dtype=bool)
    for other in others:
        minimum = config["motion"]["min_separation_m"] + np.sqrt(3) * geometry.edge / 2 + geometry.tolerance
        room &= np.linalg.norm(geometry.positions - geometry.positions[other], axis=1) >= minimum
    boundary = _boundary_voxels(world)
    clear_count = offline.los.sum(axis=1)
    open_pool = np.flatnonzero(room & ~boundary & (clear_count > 0))
    if len(open_pool):
        threshold = np.quantile(clear_count[open_pool], 0.75)
        open_pool = open_pool[clear_count[open_pool] >= threshold]
    groups = {"open": open_pool, "shadow_boundary": np.flatnonzero(room & boundary)}
    settings, scene = config["fingerprint"], config["scene"]
    results = {}
    for group, pool in groups.items():
        if not len(pool):
            results[group] = {"samples": 0}
            continue
        ids = rng.choice(pool, size=samples, replace=samples > len(pool))
        centers = geometry.positions[ids]
        offsets = rng.uniform(-0.49, 0.49, size=centers.shape) * geometry.edge
        lower = np.maximum(-0.49 * geometry.edge, scene["flight_height_min_m"] - centers[:, 2])
        upper = np.minimum(0.49 * geometry.edge, scene["flight_height_max_m"] - centers[:, 2])
        offsets[:, 2] = rng.uniform(lower, upper)
        points = centers + offsets
        direct_gains, direct_los = radio.link_gains(points)
        direct_rate = radio.preview(direct_gains, -1, reference_load)
        lookup_rate = radio.preview(offline.gains[ids], -1, reference_load)
        direct_peb = world.positioning.pebs(points, direct_gains, direct_los)
        lookup_peb = offline.peb_m[ids]
        available = np.isfinite(lookup_peb) & np.isfinite(direct_peb)
        rate_threshold, peb_threshold = settings["required_rate_bps"], settings["required_peb_m"]
        results[group] = {
            "samples": len(ids),
            "rate_mae_mbps": _mean(np.abs(lookup_rate - direct_rate) / 1e6),
            "jointly_finite_samples": int(available.sum()),
            "peb_mae_on_jointly_finite_samples_m": _mean(np.abs(lookup_peb[available] - direct_peb[available])),
            "localization_availability_disagreement_rate": _mean(np.isfinite(lookup_peb) != np.isfinite(direct_peb)),
            "rate_threshold_result": _false_pass(lookup_rate >= rate_threshold, direct_rate >= rate_threshold),
            "peb_threshold_result": _false_pass(lookup_peb <= peb_threshold, direct_peb <= peb_threshold),
        }
    return results


def _load_validation(config, world, rng, samples):
    """Exercise controlled peer admission, withdrawal and handover at a fixed query voxel."""
    geometry, radio, gains = world.geometry, world.radio, world.offline.gains
    associated = radio.associate(gains)
    connected = np.flatnonzero(associated >= 0)
    by_station = [np.flatnonzero(associated == i) for i in range(radio.station_count)]
    switch_edges = []
    for action in range(1, len(geometry.offsets)):
        successor = geometry.adjacent[connected, action]
        origins = connected[successor >= 0]
        destinations = successor[successor >= 0]
        changed = (associated[destinations] >= 0) & (associated[origins] != associated[destinations])
        switch_edges.append(np.column_stack((origins[changed], destinations[changed])))
    switch_edges = np.concatenate(switch_edges, axis=0)
    threshold = config["fingerprint"]["required_rate_bps"]
    # One fixed querying UAV and one peer. The other users are silent in this controlled probe.
    safe_distance = config["motion"]["min_separation_m"] + geometry.tolerance
    results = {}
    for scenario in ("others_unchanged", "association_join", "association_leave", "association_switch"):
        values = []
        if not len(connected) or (scenario == "association_switch" and not len(switch_edges)):
            results[scenario] = {"samples": 0}
            continue
        for _ in range(max(samples * 20, 100)):
            if len(values) >= samples:
                break
            if scenario == "association_switch":
                before, after = switch_edges[rng.integers(len(switch_edges))]
            else:
                before = after = int(rng.choice(connected))
            station = associated[before if rng.integers(2) else after]
            query = int(rng.choice(by_station[station]))
            if np.linalg.norm(geometry.positions[query] - geometry.positions[before]) < (
                safe_distance + np.linalg.norm(geometry.positions[after] - geometry.positions[before])
            ):
                continue
            active_before = scenario != "association_join"
            active_after = scenario != "association_leave"
            reference = int(rng.choice(connected))
            static_association = radio.associate(gains[[query, reference]], [True, bool(rng.integers(2))])
            current_association = radio.associate(gains[[query, before]], [True, active_before])
            static = radio.preview(gains[query], static_association[0], radio.loads(static_association))
            online = radio.preview(gains[query], current_association[0], radio.loads(current_association))
            actual = radio.service(gains[[query, after]], [True, active_after]).rate_bps[0]
            values.append([static, online, actual])
        if not values:
            results[scenario] = {"samples": 0}
            continue
        static, online, actual = np.asarray(values).T
        results[scenario] = {
            "samples": len(values),
            "static_rate_mae_mbps": _mean(np.abs(static - actual) / 1e6),
            "online_rate_mae_mbps": _mean(np.abs(online - actual) / 1e6),
            "static_rate_threshold_result": _false_pass(static >= threshold, actual >= threshold),
            "online_rate_threshold_result": _false_pass(online >= threshold, actual >= threshold),
        }
    return results


def validate_fingerprint(config, world, *, samples, seed):
    if samples <= 0:
        raise ValueError("Fingerprint validation requires a positive number of samples per group")
    spatial_seed, load_seed = np.random.SeedSequence(seed).spawn(2)
    return {
        "seed": seed,
        "samples_requested_per_group": samples,
        "voxel_representation": _spatial_validation(config, world, np.random.default_rng(spatial_seed), samples),
        "load_aware_preview": _load_validation(config, world, np.random.default_rng(load_seed), samples),
    }


