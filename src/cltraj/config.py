"""读取和校验配置，推导时序、单位转换与网络维数。"""

from copy import deepcopy
from dataclasses import dataclass, replace
import json
from math import isclose, isfinite, pi
from pathlib import Path

def dbm_to_w(dbm):
    return 10.0 ** ((dbm - 30.0) / 10.0)


@dataclass(frozen=True)
class Config:
    parameters: dict
    experiment: dict
    source: Path

    def __getitem__(self, name):
        return self.parameters[name]

    @property
    def stations(self):
        return sorted(self["scene"]["base_stations"], key=lambda row: row["id"])

    @property
    def tasks(self):
        return sorted(self["scene"]["tasks"], key=lambda row: row["uav_id"])

    @property
    def arrival_guard(self):
        return self.experiment.get("arrival_guard", False)

    @property
    def continuous_service(self):
        return self.experiment.get("continuous_service", False)

    @property
    def service_lookahead(self):
        return self.experiment.get("service_lookahead", False)

    @property
    def joint_refinement_sweeps(self):
        return self.experiment.get("joint_refinement_sweeps", 0)

    def snapshot(self):
        return {"source": str(self.source), "parameters": self.parameters, "experiment": self.experiment}


def _read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _apply_overrides(target, overrides):
    for key, value in overrides.items():
        if key not in target:
            raise ValueError(f"Unknown configuration override: {key}")
        if isinstance(target[key], dict) and isinstance(value, dict):
            _apply_overrides(target[key], value)
        else:
            target[key] = deepcopy(value)


def load_config(path):
    path = Path(path).resolve()
    data = _read(path)
    if "baseline" in data:
        baseline = _read(path.parent / data["baseline"])
        parameters = baseline["parameters"]
        _apply_overrides(parameters, data.get("overrides", {}))
        experiment = data
    else:
        parameters = data["parameters"]
        experiment = {}
    config = Config(parameters, experiment, path)
    _validate(config)
    return config


def parameter_variant(config, overrides):
    parameters = deepcopy(config.parameters)
    _apply_overrides(parameters, overrides)
    variant = replace(config, parameters=parameters)
    _validate(variant)
    return variant


def _validate(config):
    scene, timing, motion = (config[key] for key in ("scene", "timing", "motion"))
    radio, positioning, fingerprint = (config[key] for key in ("radio", "positioning", "fingerprint"))
    obs, training = (config[key] for key in ("observation", "training"))

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def coordinate(values):
        return len(values) == 3 and all(isfinite(value) for value in values)

    require(coordinate(scene["area_m"]) and min(scene["area_m"]) > 0, "Invalid scene extent")
    require(coordinate(scene["grid_origin_m"]) and scene["voxel_edge_m"] > 0, "Invalid voxel grid")
    require(scene["grid_origin_m"][2] >= 0, "Altitude is measured from the ground at z=0")
    require(scene["grid_boundary_rule"] == "whole_cell_inside", "Unsupported grid boundary rule")
    require(22.5 < scene["flight_height_min_m"] <= scene["flight_height_max_m"] <= 300,
            "Flight band lies outside the UMi-AV height domain")
    require(min(scene["building_clearance_m"], scene["uav_body_radius_m"]) >= 0, "Invalid obstacle clearance")
    buildings = scene["buildings"]
    require(len(buildings) == scene["building_count"], "Building count does not match the map")
    for row in buildings:
        require(coordinate(row["center_m"]) and coordinate(row["size_m"]) and min(row["size_m"]) > 0,
                "Invalid building center or dimensions")

    for rows, id_key, count_key in ((config.stations, "id", "bs_count"), (config.tasks, "uav_id", "uav_count")):
        require(len(rows) == scene[count_key] and len(rows) > 0, f"Invalid {count_key}")
        require(len({row[id_key] for row in rows}) == len(rows), f"Duplicate {id_key}")
    for station in config.stations:
        require(coordinate(station["position_m"]) and isfinite(station["azimuth_deg"]), "Invalid base station")
    for task in config.tasks:
        require(coordinate(task["start_m"]) and coordinate(task["goal_m"]), "Invalid task coordinates")

    stages = [timing[name] for name in ("control_s", "move_s", "positioning_s", "data_s")]
    require(min(stages) > 0 and isclose(sum(stages), timing["cycle_s"], rel_tol=0, abs_tol=1e-9),
            "The four stages must sum to the cycle duration")
    require(timing["prs_per_bs_s"] > 0 and timing["prs_guard_total_s"] >= 0
            and len(config.stations) * timing["prs_per_bs_s"] + timing["prs_guard_total_s"]
            <= timing["positioning_s"] + 1e-9, "PRS transmissions exceed the positioning stage")
    require(min(timing["control_delivery_bound_s"], timing["control_compute_budget_s"]) >= 0
            and timing["control_delivery_bound_s"] + timing["control_compute_budget_s"] <= timing["control_s"] + 1e-9,
            "Control delivery and computation exceed the control stage")
    offsets = motion["action_offsets"]
    require(len(offsets) == motion["action_count"] == 27 and offsets[0] == [0, 0, 0]
            and len({tuple(row) for row in offsets}) == 27
            and all(len(row) == 3 and all(type(x) is int and abs(x) <= 1 for x in row) for row in offsets),
            "Expected 27 distinct neighbor offsets with action 0 reserved for hover")
    require(min(motion["max_speed_m_s"], motion["min_separation_m"]) > 0 and motion["arrival_radius_m"] >= 0
            and motion["segment_obstacle_inflation_m"] >= 0 and motion["shield_order"] == "uav_id_ascending"
            and motion["arrived_behavior"] == "hover_and_exit_next_load", "Unsupported motion or safety settings")

    require(min(radio["carrier_hz"], radio["data_bandwidth_hz"], radio["prs_noise_bandwidth_hz"]) > 0,
            "Invalid carrier or bandwidth")
    if "max_data_spectral_efficiency_bps_hz" in radio:
        efficiency = radio["max_data_spectral_efficiency_bps_hz"]
        require(isfinite(efficiency) and efficiency > 0, "Invalid data spectral efficiency cap")
    curve_keys = ("data_spectral_efficiency_factor", "data_sinr_min_db", "data_sinr_saturation_db")
    if any(key in radio for key in curve_keys):
        require(all(key in radio for key in (*curve_keys, "max_data_spectral_efficiency_bps_hz")),
                "Incomplete data link performance curve")
        factor, minimum, saturation = (radio[key] for key in curve_keys)
        require(0 < factor <= 1 and isfinite(minimum) and isfinite(saturation) and minimum < saturation,
                "Invalid data link performance curve")
    require(radio["propagation_model"] == "3gpp_tr_36_777_umi_av"
            and radio["association"] == "strongest_accessible_power_tie_lowest_id"
            and radio["data_scheduling"] == "equal_time_tdma_full_bandwidth"
            and radio["prs_scheduling"] == "sequential_bs_broadcast"
            and radio["tx_antenna_model"] == "3gpp_element_vertical_ula"
            and not any(radio[name] for name in ("shadowing_enabled", "fast_fading_enabled",
                                                "hard_distance_cutoff_enabled")),
            "Unsupported radio model or scheduling options")
    require(radio["ground_background_users"] == 0, "The CL radio model serves task UAVs only")
    require(radio["tx_vertical_elements"] >= 1 and min(radio["tx_element_horizontal_3db_deg"],
            radio["tx_element_vertical_3db_deg"], radio["tx_vertical_spacing_lambda"]) > 0,
            "Invalid antenna pattern")
    require(min(positioning[key] for key in ("c_m_s", "rms_bandwidth_hz", "effective_observation_s")) > 0,
            "Invalid calibrated PRS parameters")
    kappa = positioning["c_m_s"] ** 2 / (
        8 * pi ** 2 * positioning["rms_bandwidth_hz"] ** 2
        * radio["prs_noise_bandwidth_hz"] * positioning["effective_observation_s"]
    )
    require(isclose(positioning["kappa_prs_m2"], kappa, rel_tol=1e-6), "PRS kappa requires recalibration")
    require(positioning["sync_residual_std_s"] >= 0 and positioning["min_anchor_count"] >= 4
            and positioning["sync_cross_station_correlation"] == 0 and not positioning["nlos_ranging_enabled"]
            and positioning["anchor_selection"] == "accessible_geometric_los_first_path_resolvable"
            and positioning["reference_anchor"] == "lowest_original_bs_id"
            and positioning["subtract_nominal_tx_times"] and positioning["receiver_clock_drift_s_per_s"] == 0
            and not positioning["sample_measurement_noise"], "Unsupported PRS measurement settings")

    rate, peb = fingerprint["required_rate_bps"], fingerprint["required_peb_m"]
    wc, wl = fingerprint["communication_weight"], fingerprint["localization_weight"]
    require(peb > 0 and 0 <= fingerprint["delta_rate_bps"] < rate and fingerprint["delta_peb_m"] >= 0
            and min(fingerprint["alpha_rate_per_bps"], fingerprint["alpha_inverse_peb_m"]) > 0
            and min(wc, wl, fingerprint["time_service_lambda"]) >= 0 and isclose(wc + wl, 1)
            and not fingerprint["auto_calibration"], "Invalid fingerprint mapping or weights")
    require(obs["neighbor_slots"] >= 0 and obs["neighbor_radius_m"] >= 0 and obs["navigation_scale_m"] > 0
            and obs["pad_value"] == 0,
            "Invalid observation configuration")
    require(type(config.arrival_guard) is bool, "arrival_guard must be a boolean")
    require(type(config.continuous_service) is bool and (not config.continuous_service or config.arrival_guard),
            "continuous_service requires the shared arrival guard")
    require(type(config.service_lookahead) is bool and (not config.service_lookahead or config.arrival_guard),
            "service_lookahead requires the shared arrival guard")
    sweeps = config.joint_refinement_sweeps
    require(type(sweeps) is int and sweeps >= 0 and (
        not sweeps or (config.service_lookahead and "max_data_spectral_efficiency_bps_hz" in radio)),
        "Joint refinement requires service lookahead and a finite downlink rate ceiling")
    obs["actor_input_dim"] = (7 + 4 * len(offsets) + 5 * obs["neighbor_slots"]
                              + len(config.stations) + int(config.arrival_guard))
    obs["critic_input_dim"] = 7 * len(config.tasks) + int(config.arrival_guard)
    require(training["parallel_envs"] == 1 and training["shared_actor"] and training["centralized_critic"]
            and not training["recurrent_policy"] and training["bootstrap_on_truncation"]
            and training["exclude_inactive_actor_samples"] and training["gamma"] == 1
            and not any(training[key] for key in ("arrival_bonus", "collision_penalty", "energy_reward_weight",
                                                  "curriculum_enabled")),
            "Unsupported MAPPO rollout or reward settings")
    prior_weight = training.get("navigation_logit_weight", 0.0)
    require(type(prior_weight) in (int, float) and isfinite(prior_weight) and prior_weight >= 0,
            "Invalid navigation logit weight")
    slack = training.get("navigation_slack_m", 0.0)
    ranking_weight = training.get("counterfactual_ranking_weight", 0.0)
    require(type(slack) in (int, float) and isfinite(slack) and slack >= 0
            and (slack == 0 or (prior_weight > 0 and config.arrival_guard)), "Invalid navigation slack")
    require(type(ranking_weight) in (int, float) and isfinite(ranking_weight) and ranking_weight >= 0
            and (ranking_weight == 0 or slack > 0), "Action ranking requires navigation slack")
    require(min(training[key] for key in ("episode_step_cap", "total_joint_steps", "rollout_steps_per_update",
                                         "ppo_epochs", "mini_batches_per_epoch")) > 0, "Invalid training budget")
    numerics, repeat = config["numerics"], config["reproducibility"]
    require(numerics["geometry_dtype"] == "float64" and numerics["network_dtype"] == "float32"
            and 0 <= numerics["fim_relative_eigenvalue_threshold"] < 1
            and numerics["invalid_peb"] == "inf" and numerics["fim_diagonal_regularization"] == 0,
            "Unsupported geometry precision or positioning regularization")
    require(repeat["rng"] == "numpy.random.PCG64" and repeat["evaluation_episodes"] == 1
            and repeat["evaluation_action_rule"] == "argmax_tie_lowest_action_id"
            and repeat["checkpoint_selection"] == "final_update_checkpoint",
            "Unsupported evaluation or reproducibility settings")
