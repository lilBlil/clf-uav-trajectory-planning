"""组织多无人机观测、联合动作执行、服务重算及奖励结算。"""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np

from .fingerprint import Fingerprint, FingerprintMap
from .geometry import Geometry
from .navigation import ArrivalGuard, ArrivalPlan
from .positioning import Positioning
from .radio import Radio, RadioService
from .safety import Safety, SafetyResult


@dataclass(frozen=True)
class World:
    geometry: Geometry
    radio: Radio
    positioning: Positioning
    offline: FingerprintMap
    service_penalty: np.ndarray | None = None
    _service_navigation_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def build(cls, config, cache_dir=None):
        geometry = Geometry(config)
        radio = Radio(config, geometry)
        positioning = Positioning(config, radio)
        offline = FingerprintMap.build(config, geometry, radio, positioning, cache_dir)
        service_penalty = None
        if config.continuous_service or config.service_lookahead:
            limits = config["fingerprint"]
            rate_bound = radio.lower_rate_bound(offline.gains, len(config.tasks))
            rate_ok = rate_bound >= limits["required_rate_bps"]
            peb_ok = offline.peb_m <= limits["required_peb_m"]
            if config.continuous_service:
                geometry.restrict_voxels(rate_ok & peb_ok)
            if config.service_lookahead:
                weights = np.array([limits["communication_weight"], limits["localization_weight"]])
                service_penalty = weights[0] * ~rate_ok + weights[1] * ~peb_ok
                if config.joint_refinement_sweeps:
                    reference = radio.spatial_reference_rates(offline.gains, len(config.tasks))
                    scores = Fingerprint(config, radio, offline).normalize(reference, offline.peb_m)
                    service_penalty = service_penalty + 1 - scores @ weights
                service_penalty *= limits["time_service_lambda"]
                service_penalty.setflags(write=False)
        return cls(geometry, radio, positioning, offline, service_penalty)

    def service_navigation_distances(self, goals):
        if self.service_penalty is None:
            raise ValueError("The world was built without service lookahead")
        key = tuple(int(goal) for goal in goals)
        if key not in self._service_navigation_cache:
            self._service_navigation_cache[key] = self.geometry.navigation_distances(
                goals, voxel_penalty=self.service_penalty)
        return self._service_navigation_cache[key]


@dataclass(frozen=True)
class Observation:
    local: np.ndarray
    state: np.ndarray
    action_mask: np.ndarray
    navigation_m: np.ndarray
    active: np.ndarray
    terminated: bool
    arrival_spare_cycles: int = 0
    service_navigation_m: np.ndarray | None = None

    @property
    def policy_navigation_m(self):
        return self.navigation_m if self.service_navigation_m is None else self.service_navigation_m


@dataclass(frozen=True)
class PlanningState:
    voxels: np.ndarray
    active: np.ndarray
    association: np.ndarray
    load: np.ndarray
    arrival: ArrivalPlan | None

    def __post_init__(self):
        for array in (self.voxels, self.active, self.association, self.load):
            array.setflags(write=False)

    @property
    def terminated(self):
        return not self.active.any()


@dataclass(frozen=True)
class StepResult:
    state: PlanningState
    safety: SafetyResult
    radio: RadioService
    peb_m: np.ndarray
    fingerprint: np.ndarray
    reward: float
    navigation_fallback: bool


@dataclass(frozen=True)
class Transition:
    observation: Observation
    candidate_actions: np.ndarray
    safety: SafetyResult
    positions_m: np.ndarray
    active_before: np.ndarray
    arrived: np.ndarray
    radio: RadioService
    peb_m: np.ndarray
    actual_fingerprint: np.ndarray
    reward: float
    motion_control_seconds: float
    navigation_fallback: bool = False

    @property
    def terminated(self):
        return self.observation.terminated


class Environment:
    def __init__(self, config, world, *, candidate_fingerprint=True):
        self.config, self.world = config, world
        self.candidate_fingerprint = candidate_fingerprint
        self.geometry, self.radio = world.geometry, world.radio
        self.fingerprint = Fingerprint(config, world.radio, world.offline)
        self.safety = Safety(config, world.geometry)
        self.agent_count = len(config.tasks)
        self.rows = np.arange(self.agent_count)
        self.starts = np.array([self.geometry.voxel_id(task["start_m"], require_center=True) for task in config.tasks])
        permitted = self.geometry.adjacent[:, 0] >= 0
        if not permitted[self.starts].all():
            raise ValueError("A task starts outside the continuously served voxels")
        self.goals = np.asarray([task["goal_m"] for task in config.tasks])
        radius = config["motion"]["arrival_radius_m"]
        self.goal_sets = []
        for goal in self.goals:
            center = self.geometry.voxel_id(goal, require_center=True)
            if radius == 0:
                goals = np.array([center]) if permitted[center] else np.empty(0, dtype=int)
            else:
                dist = np.linalg.norm(self.geometry.positions - goal, axis=1)
                goals = np.flatnonzero(permitted & (dist <= radius + self.geometry.tolerance))
            if not len(goals):
                raise ValueError("No goal voxel meets the continuous-service requirement")
            self.goal_sets.append(goals)
        self.navigation = np.stack([self.geometry.navigation_distances(goals) for goals in self.goal_sets])
        self.service_navigation = None
        if config.service_lookahead and candidate_fingerprint:
            self.service_navigation = np.stack([world.service_navigation_distances(goals) for goals in self.goal_sets])
        if not np.isfinite(self.navigation[self.rows, self.starts]).all():
            raise ValueError("At least one task goal is unreachable from its start voxel")
        self.safety.apply(self.starts, np.zeros(self.agent_count, dtype=int))
        settings = config["fingerprint"]
        self.weights = np.array([settings["communication_weight"], settings["localization_weight"]])
        self.service_weight = settings["time_service_lambda"]
        self.obs = config["observation"]
        self.max_action_distance_m = self.geometry.action_lengths.max()
        self.unreachable_m = len(self.geometry.positions) * self.max_action_distance_m
        training = config["training"]
        self.arrival_guard = None
        self._state = None
        if config.arrival_guard:
            self.arrival_guard = ArrivalGuard(self.geometry, self.safety, self.navigation,
                                              config["training"]["episode_step_cap"])

    def reset(self):
        voxels = self.starts.copy()
        plan = self.arrival_guard.initial_plan(voxels) if self.arrival_guard is not None else None
        active = self.navigation[self.rows, voxels] > 0
        association = self.radio.associate(self.world.offline.gains[voxels], active)
        self._state = PlanningState(voxels, active, association, self.radio.loads(association), plan)
        return self._timed_observation()

    def snapshot(self):
        if self._state is None:
            raise RuntimeError("Reset the environment before taking a planning snapshot")
        return self._state

    def register_arrival_route(self, positions):
        state = self.snapshot()
        if state.arrival is None:
            return False
        plan = self.arrival_guard.certify_route(positions, state.voxels, state.arrival.remaining)
        if plan is None:
            return False
        self._state = replace(state, arrival=plan)
        return True

    @property
    def voxels(self):
        return self.snapshot().voxels

    @property
    def active(self):
        return self.snapshot().active

    def _action_options(self, state):
        destinations = self.geometry.adjacent[state.voxels].copy()
        destinations[~state.active, 1:] = -1
        feasible = destinations >= 0
        raw_distance = self.navigation[self.rows[:, None], np.maximum(destinations, 0)]
        distance = np.where(feasible, raw_distance, np.inf)
        return destinations, feasible, distance

    def critic_features(self, state):
        coords = (self.geometry.positions[state.voxels] - self.geometry.origin) / self.geometry.extent
        goals = (self.goals - self.geometry.origin) / self.geometry.extent
        remaining = [] if state.arrival is None else [state.arrival.remaining / self.arrival_guard.horizon]
        return np.concatenate((coords.ravel(), goals.ravel(), state.active, remaining)).astype(np.float32)

    def counterfactual_outcomes(self, state, candidates):
        """Evaluate rewards and successor Critic inputs for legal alternative actions."""
        destinations = self._counterfactual_destinations(state, candidates)
        return self._counterfactual_outcomes_at(state, destinations)

    def _counterfactual_destinations(self, state, candidates):
        branches = self.safety.apply_batch(state.voxels, candidates)
        if state.arrival is None:
            return np.stack([branch.destinations for branch in branches])
        return self.arrival_guard.counterfactual_destinations(state.voxels, branches, state.arrival)

    def _counterfactual_outcomes_at(self, state, destinations):
        _, _, _, costs = self.evaluate_endpoints(destinations, np.broadcast_to(state.active, destinations.shape))
        active = state.active & (self.navigation[self.rows, destinations] > 0)
        nonterminal = np.flatnonzero(active.any(axis=-1))
        coords = (self.geometry.positions[destinations[nonterminal]] - self.geometry.origin) / self.geometry.extent
        goals = (self.goals - self.geometry.origin) / self.geometry.extent
        features = [coords.reshape(len(nonterminal), self.agent_count * 3),
                    np.broadcast_to(goals.ravel(), (len(nonterminal), goals.size)), active[nonterminal]]
        if state.arrival is not None:
            remaining = (state.arrival.remaining - 1) / self.arrival_guard.horizon
            features.append(np.full((len(nonterminal), 1), remaining))
        return -costs, nonterminal, np.concatenate(features, axis=1).astype(np.float32)

    def _observe(self, state):
        positions = self.geometry.positions[state.voxels]
        destinations, feasible, distance = self._action_options(state)
        action_features = np.zeros((*destinations.shape, 4))
        action_features[..., 0] = feasible
        action_features[..., 1] = np.where(feasible, np.minimum(distance, self.unreachable_m), 0)
        action_features[..., 1] /= self.obs["navigation_scale_m"]
        if self.candidate_fingerprint:
            for agent in self.rows[state.active]:
                mask = feasible[agent]
                _, _, scores = self.fingerprint.preview(destinations[agent, mask], state.association[agent], state.load)
                action_features[agent, mask, 2:] = scores

        neighbor_slots = self.obs["neighbor_slots"]
        neighbors = np.full((self.agent_count, neighbor_slots, 5), self.obs["pad_value"])
        for agent, position in enumerate(positions):
            relative = positions - position
            separations = np.linalg.norm(relative, axis=1)
            candidates = np.flatnonzero((separations <= self.obs["neighbor_radius_m"]) & (self.rows != agent))
            selected = candidates[np.argsort(separations[candidates], kind="stable")[:neighbor_slots]]
            neighbors[agent, :len(selected), :3] = relative[selected] / self.geometry.extent
            neighbors[agent, :len(selected), 3] = state.active[selected]
            neighbors[agent, :len(selected), 4] = 1

        coords = (positions - self.geometry.origin) / self.geometry.extent
        goals = (self.goals - self.geometry.origin) / self.geometry.extent
        active = state.active.copy()
        remaining = np.empty(0)
        if state.arrival is not None:
            remaining = np.array([state.arrival.remaining / self.arrival_guard.horizon])
        critic = self.critic_features(state)
        load = np.broadcast_to(state.load / self.agent_count, (self.agent_count, self.radio.station_count))
        local = np.concatenate((coords, goals, active[:, None], action_features.reshape(self.agent_count, -1),
                                neighbors.reshape(self.agent_count, -1), load,
                                np.broadcast_to(remaining, (self.agent_count, len(remaining)))),
                               axis=1).astype(np.float32)
        spare = 0 if state.arrival is None else state.arrival.remaining - len(state.arrival.actions)
        service_navigation = None
        if self.service_navigation is not None and spare > 0:
            candidate_costs = self.service_navigation[self.rows[:, None], np.maximum(destinations, 0)]
            service_navigation = np.where(feasible, candidate_costs, np.inf)
        return Observation(local, critic, feasible, distance, active, state.terminated, spare, service_navigation)

    def _timed_observation(self):
        started = perf_counter()
        observation = self._observe(self._state)
        self.observation_seconds = perf_counter() - started
        return observation

    def evaluate_endpoints(self, voxels, active):
        offline = self.world.offline
        peb = offline.peb_m[voxels]
        service = self.radio.service(offline.gains[voxels], active)
        scores = self.fingerprint.normalize(service.rate_bps, peb)
        costs = np.mean(active * self.agent_costs(scores), axis=-1)
        return service, peb, scores, costs

    def agent_costs(self, scores):
        return 1 + self.service_weight * (1 - scores @ self.weights)

    def planning_cost(self, voxels, active, peb_trigger=None):
        _, peb, _, costs = self.evaluate_endpoints(voxels, active)
        if peb_trigger is None:
            return costs
        # The refinement compares joint and peer-only costs, which must stay finite during outages.
        penalty_limit = 2 * self.config["fingerprint"]["required_peb_m"]
        bounded_peb = np.minimum(peb, penalty_limit)
        excess = (peb > peb_trigger) + np.maximum(0, bounded_peb / peb_trigger - 1)
        return costs + self.weights[1] * np.where(active, excess, 0).mean(axis=-1)

    def joint_quality_cost(self, voxels, active):
        """Score timed joint routes using realized load and continuous service margins."""
        offline = self.world.offline
        peb = offline.peb_m[voxels]
        rates = self.radio.service(offline.gains[voxels], active).rate_bps
        limits = self.config["fingerprint"]
        ceiling = self.radio.data_fraction * self.radio.bandwidth * self.radio.max_data_spectral_efficiency
        communication = 1 - rates / ceiling
        positioning = np.minimum(peb / (2 * limits["required_peb_m"]), 1)
        outage = (rates < limits["required_rate_bps"]) | (peb > limits["required_peb_m"])
        risk = self.weights[0] * communication + self.weights[1] * positioning + outage
        return np.mean(np.where(active, 1 + self.service_weight * risk, 0), axis=-1)

    def _resolve_motion(self, state, candidates, action_mask):
        if state.terminated:
            raise RuntimeError("Reset the environment to an active task before stepping")
        candidates = np.asarray(candidates)
        action_count = len(self.geometry.offsets)
        if (candidates.shape != (self.agent_count,) or not np.issubdtype(candidates.dtype, np.integer)
                or np.any((candidates < 0) | (candidates >= action_count))
                or np.any((~state.active) & (candidates != 0))):
            raise ValueError("Expected one legal candidate action per UAV")
        if action_mask is None:
            action_mask = self._action_options(state)[1]
        if not action_mask[self.rows, candidates].all():
            raise ValueError("A proposed action must stay within the feasible graph")
        safe = self.safety.apply(state.voxels, candidates)
        fallback = False
        plan = state.arrival
        if plan is not None:
            safe, fallback, plan = self.arrival_guard.simulate(state.voxels, safe, plan)
        return safe, fallback, plan

    def _settle(self, state, safe, fallback, plan):
        service, peb, scores, cost = self.evaluate_endpoints(safe.destinations, state.active)
        active = state.active & (self.navigation[self.rows, safe.destinations] > 0)
        association = np.where(active, service.association, -1)
        after = PlanningState(safe.destinations, active, association, self.radio.loads(association), plan)
        return StepResult(after, safe, service, peb, scores, -float(cost), fallback)

    def simulate(self, state, candidates, *, action_mask=None):
        """Resolve a joint action from a snapshot without committing its state."""
        return self._settle(state, *self._resolve_motion(state, candidates, action_mask))

    def step(self, candidates):
        before = self.snapshot()
        started = perf_counter()
        resolved = self._resolve_motion(before, candidates, action_mask=None)
        control_seconds = perf_counter() - started
        result = self._settle(before, *resolved)
        self._state = result.state
        return Transition(self._timed_observation(), np.asarray(candidates).copy(), result.safety,
                          self.geometry.positions[self.voxels], before.active.copy(), before.active & ~self.active,
                          result.radio, result.peb_m, result.fingerprint, result.reward, control_seconds,
                          result.navigation_fallback)
