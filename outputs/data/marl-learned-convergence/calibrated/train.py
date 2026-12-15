"""Pilot shared progress shaping under a fixed MARL training and evaluation protocol."""

import argparse
from dataclasses import replace
from heapq import heappop, heappush
import json
from pathlib import Path
import runpy
from statistics import mean

import numpy as np
import torch
from torch import nn

from cltraj.config import parameter_variant
from cltraj.env import Environment
from cltraj.evaluation import evaluate_policy
from cltraj.navigation import ArrivalGuard
from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO, _network
from cltraj.policies.geodesic import act as geometric
from cltraj.policies.qmix import QMIX
from cltraj.policies.trajectory_refinement import TrajectoryRefinement
from cltraj.records import write_json, write_json_line
from cltraj.study import Study
from cltraj.tasks import TrainingTasks


HERE = Path(__file__).resolve().parent
METHODS = ("counterfactual", "mappo", "qmix", "ippo")
EPISODES = 640
BATCH_SIZE = 8
EVALUATION_INTERVAL = 80
PROGRESS_WEIGHT = 1.0
NAVIGATION_LOGIT_WEIGHT = 0.0
ACTION_TARGET_TEMPERATURE = 0.15
TEACHER_EPOCHS = 5
CALIBRATION_START = 400
CALIBRATION_END = 560


def calibrated_value(episodes, initial, final, start=CALIBRATION_START, end=CALIBRATION_END):
    progress = np.clip((episodes - start) / (end - start), 0.0, 1.0)
    return float(initial + progress * (final - initial))


class AdvanceOnBlock(ArrivalGuard):
    @staticmethod
    def blocked(proposal):
        return proposal.intervention.any() and not proposal.actions.any()

    def planned_step(self, voxels, plan):
        result = self.safety.apply(voxels, np.asarray(plan.actions[0]))
        if result.intervention.any():
            raise RuntimeError("The stored completion plan failed its safety check")
        return result

    def simulate(self, voxels, proposal, plan):
        if self.blocked(proposal) and any(plan.actions[0]):
            planned = self.planned_step(voxels, plan)
            accepted, _, tail = super().simulate(voxels, replace(planned, intervention=proposal.intervention), plan)
            return accepted, True, tail
        return super().simulate(voxels, proposal, plan)

    def counterfactual_destinations(self, voxels, proposals, plan):
        destinations = super().counterfactual_destinations(voxels, proposals, plan)
        if any(plan.actions[0]):
            blocked = [index for index, proposal in enumerate(proposals) if self.blocked(proposal)]
            if blocked:
                destinations[blocked] = self.planned_step(voxels, plan).destinations
        return destinations


class EvaluationEnvironment(Environment):
    def __init__(self, config, world, **kwargs):
        super().__init__(config, world, **kwargs)
        if self.arrival_guard is not None:
            self.arrival_guard = AdvanceOnBlock(self.geometry, self.safety, self.navigation, self.arrival_guard.horizon)


class ProgressEnvironment(EvaluationEnvironment):
    def potential(self, voxels):
        distance = self.navigation[self.rows, voxels].mean(axis=-1)
        return -PROGRESS_WEIGHT * distance / self.config["scene"]["voxel_edge_m"]

    def step(self, candidates):
        before = self.potential(self.snapshot().voxels)
        transition = super().step(candidates)
        self.unshaped_reward = transition.reward
        bonus = self.config["training"]["gamma"] * self.potential(self.snapshot().voxels) - before
        return replace(transition, reward=transition.reward + float(bonus))

    def counterfactual_outcomes(self, state, candidates):
        destinations = self._counterfactual_destinations(state, candidates)
        rewards, rows, features = self._counterfactual_outcomes_at(state, destinations)
        bonus = self.config["training"]["gamma"] * self.potential(destinations) - self.potential(state.voxels)
        return rewards + bonus, rows, features


def reference_cost_to_go(neighbors, endpoint_cost, goals):
    distances = np.full(len(neighbors), np.inf)
    distances[goals] = 0
    queue = [(0.0, int(goal)) for goal in goals]
    while queue:
        distance, voxel = heappop(queue)
        if distance > distances[voxel]:
            continue
        candidate = distance + endpoint_cost[voxel]
        for predecessor in neighbors[voxel][1:]:
            if predecessor >= 0 and candidate < distances[predecessor]:
                distances[predecessor] = candidate
                heappush(queue, (candidate, predecessor))
    return distances


class MapProgressEnvironment(ProgressEnvironment):
    def __init__(self, config, world, **kwargs):
        super().__init__(config, world, **kwargs)
        reference_rates = self.radio.spatial_reference_rates(world.offline.gains, self.agent_count)
        scores = self.fingerprint.normalize(reference_rates, world.offline.peb_m)
        costs = self.agent_costs(scores)
        neighbors = self.geometry.adjacent.tolist()
        self.reference_costs = np.stack([reference_cost_to_go(neighbors, costs, goals) for goals in self.goal_sets])

    def reference_potential(self, voxels):
        return -self.reference_costs[self.rows, voxels].mean(axis=-1)

    def step(self, candidates):
        ref_before = self.reference_potential(self.snapshot().voxels)
        transition = super().step(candidates)
        self.rank_actual = self.unshaped_reward + self.reference_potential(self.snapshot().voxels) - ref_before
        return transition

    def counterfactual_outcomes(self, state, candidates):
        destinations = self._counterfactual_destinations(state, candidates)
        rewards, rows, features = self._counterfactual_outcomes_at(state, destinations)
        self.rank_alternatives = rewards + self.reference_potential(destinations) - self.reference_potential(state.voxels)
        return rewards + self.potential(destinations) - self.potential(state.voxels), rows, features


class RecordedTrainingTasks(TrainingTasks):
    def __init__(self, cases, worlds, seed, environment_class=ProgressEnvironment):
        super().__init__(cases, worlds, seed, candidate_fingerprint=True, environment_class=environment_class)
        self.unshaped_returns = []

    def reset(self):
        self.raw_return = 0.0
        self.episode_steps = 0
        return super().reset()

    def step(self, actions):
        transition = super().step(actions)
        self.raw_return += self.current.unshaped_reward
        self.episode_steps += 1
        if transition.terminated or self.episode_steps == self.current.config["training"]["episode_step_cap"]:
            self.unshaped_returns.append(self.raw_return)
        return transition


class CandidateScorer(nn.Module):
    """Share learned scoring parameters over the candidate motion directions."""

    def __init__(self, config):
        super().__init__()
        motion = config["motion"]
        self.actions = motion["action_count"]
        self.context_start = 7 + 4 * self.actions
        self.distance_scale = config["observation"]["navigation_scale_m"] / config["scene"]["voxel_edge_m"]
        self.register_buffer("offsets", torch.tensor(motion["action_offsets"], dtype=torch.float32))
        self.progress_weight = nn.Parameter(torch.zeros(()))
        context_dim = 7 + config["observation"]["actor_input_dim"] - self.context_start
        training = config["training"]
        self.scorer = _network(context_dim + 6, 1, training, training["actor_output_init_gain"])

    def forward(self, local):
        candidates = local[..., 7:self.context_start].unflatten(-1, (self.actions, 4))
        distance = candidates[..., 1]
        progress = torch.where(candidates[..., 0] > 0, (distance[..., :1] - distance) * self.distance_scale, 0.0)
        context = torch.cat((local[..., :7], local[..., self.context_start:]), dim=-1)
        context = context.unsqueeze(-2).expand(*progress.shape, context.shape[-1])
        offsets = self.offsets.expand(*progress.shape, 3)
        features = torch.cat((progress.unsqueeze(-1), candidates[..., 2:], offsets, context), dim=-1)
        return self.scorer(features).squeeze(-1) + self.progress_weight * progress


class BranchAdvantageMAPPO(CounterfactualMAPPO):
    def _counterfactual_actor_advantage(self, samples, returns, rows, agents):
        del returns
        gamma = self.settings["gamma"]
        values = np.asarray([sample.reward + gamma * sample.next_value for sample in samples])
        baseline = np.stack([sample.counterfactual_baseline for sample in samples])
        return (values[rows] - baseline[rows, agents]).astype(np.float32)


class CounterfactualTargetMAPPO(BranchAdvantageMAPPO):
    def _navigation_prior(self, navigation, mask, spare_cycles):
        return torch.zeros_like(navigation, dtype=torch.float32), mask

    def _counterfactual_rank_targets(self, rewards, branch_values):
        return rewards

    def _ranking_loss(self, logits, action_values, eligible):
        scaled = (action_values / ACTION_TARGET_TEMPERATURE).masked_fill(~eligible, self.masked_logit)
        targets = torch.softmax(scaled, dim=-1)
        return -(targets * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


class MapTargetMAPPO(CounterfactualTargetMAPPO):
    def counterfactual_baseline(self, environment, *args, **kwargs):
        self.training_environment = environment.current
        return super().counterfactual_baseline(environment, *args, **kwargs)

    def _counterfactual_rank_targets(self, rewards, branch_values):
        env = self.training_environment
        return env.rank_alternatives if np.ndim(rewards) else env.rank_actual


class CalibratedMapMAPPO(MapTargetMAPPO):
    policy_temperature = 1.0

    def _logits(self, local, mask, prior=None):
        return super()._logits(local, mask, prior) / self.policy_temperature

    def _ranking_loss(self, logits, action_values, eligible):
        temperature = ACTION_TARGET_TEMPERATURE * self.policy_temperature
        scaled = (action_values / temperature).masked_fill(~eligible, self.masked_logit)
        targets = torch.softmax(scaled, dim=-1)
        return -(targets * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def use_candidate_scorer(model, config, seed):
    torch.manual_seed(seed)
    training = config["training"]
    optimizer_options = {"betas": tuple(training["adam_betas"]), "eps": training["adam_epsilon"]}
    if isinstance(model, QMIX):
        model.agent = CandidateScorer(config)
        model.target_agent = CandidateScorer(config).requires_grad_(False)
        model._sync_target()
        model.parameters = [*model.agent.parameters(), *model.mixer.parameters()]
        model.optimizer = torch.optim.Adam(model.parameters, lr=model.settings["learning_rate"], **optimizer_options)
    else:
        model.actor = CandidateScorer(config)
        model.actor_optimizer = torch.optim.Adam(model.actor.parameters(), lr=training["actor_learning_rate"],
                                                 weight_decay=training["weight_decay"], **optimizer_options)


class TimedRouteTeacher:
    def __init__(self, cases, worlds):
        self.environments = [EvaluationEnvironment(case, worlds.get(case)) for _, case in cases]
        self.hops = []
        self.total_trajectories = 0
        self.total_samples = 0

    @torch.no_grad()
    def demonstrations(self, policy):
        features, masks, actions = [], [], []
        completed = 0
        for i, env in enumerate(self.environments):
            observation = env.reset()
            state = env.snapshot()
            planner = TrajectoryRefinement(env, policy, sweeps=1)
            if i == len(self.hops):
                self.hops.append(np.stack([planner._remaining_hops(goals) for goals in env.goal_sets]))
            hops = self.hops[i]
            route = planner._actor_rollout(state, hops)
            if route is None:
                continue
            route, _ = planner._refine(state, route, hops)
            if not env.register_arrival_route(route):
                raise RuntimeError("Teacher route failed the common safety certificate")
            for destination in route[1:]:
                if observation.terminated:
                    break
                active = observation.active
                matched = env.geometry.adjacent[env.voxels] == destination[:, None]
                chosen = matched.argmax(axis=-1)
                features.append(observation.local[active])
                masks.append(observation.action_mask[active])
                actions.append(chosen[active])
                transition = env.step(chosen)
                if not np.array_equal(env.voxels, destination):
                    raise RuntimeError("Teacher rollout and certified route diverged")
                observation = transition.observation
            completed += 1
        if not completed:
            return None
        self.total_trajectories += completed
        self.total_samples += sum(len(row) for row in actions)
        return tuple(torch.as_tensor(np.concatenate(data)) for data in (features, masks, actions))

    def improve(self, model):
        batch = self.demonstrations(model.act)
        if batch is None:
            return None
        local, mask, chosen = batch
        losses = []
        for _ in range(TEACHER_EPOCHS):
            logits = model._logits(local, mask)
            loss = torch.nn.functional.cross_entropy(logits, chosen)
            model._optimize(model.actor, model.actor_optimizer, loss)
            losses.append(float(loss.item()))
        return {"mean_policy_loss": mean(losses), "teacher_trajectories_total": self.total_trajectories,
                "teacher_actions_total": self.total_samples}


def experiment(scenario="continuous"):
    source = runpy.run_path("outputs/data/marl-episode-training/train.py")
    protocol, config = source["setup"]()
    if config["training"]["gamma"] != 1:
        raise ValueError("The pilot compares unshaped undiscounted rewards")
    overrides = {"training": {"navigation_logit_weight": NAVIGATION_LOGIT_WEIGHT}}
    if scenario == "service":
        config = replace(config, experiment={**config.experiment, "continuous_service": False})
        overrides["fingerprint"] = {"time_service_lambda": 3.0}
    config = parameter_variant(config, overrides)
    return source, protocol, config


def evaluate_cases(cases, worlds, policy):
    rows = {}
    for name, config in cases:
        env = EvaluationEnvironment(config, worlds.get(config))
        metrics = evaluate_policy(config, env, policy)
        rows[name] = {"reward": -metrics["objective_cost_observed"], "cycles": metrics["joint_steps"],
                      "rate": metrics["mean_rate_mbps"], "peb": metrics["mean_finite_peb_m"],
                      "all_arrived": metrics["all_arrived"], "guard_fallbacks": metrics["navigation_fallback_steps"]}
    return {"reward": mean(row["reward"] for row in rows.values()),
            "cycles": mean(row["cycles"] for row in rows.values()),
            "arrived": sum(row["all_arrived"] for row in rows.values()), "tasks": rows}


def train(method, actor, episodes_budget, scenario, calibration):
    source, protocol, config = experiment(scenario)
    seed = protocol["seed"]
    root = HERE if scenario == "continuous" else HERE / scenario
    if calibration != "none":
        root = root / calibration
    directory = root / method if actor == "flat" else root / actor / method
    directory.mkdir(parents=True, exist_ok=True)
    study = Study(config, source["CACHE"], directory)
    environment_class = MapProgressEnvironment if actor in ("map-target", "map-refine") else ProgressEnvironment
    env = RecordedTrainingTasks(study.train_cases, study.worlds, seed, environment_class)
    policy_class = {"shared-td": BranchAdvantageMAPPO, "shared-target": CounterfactualTargetMAPPO,
                    "map-target": MapTargetMAPPO, "map-refine": MapTargetMAPPO}.get(
        actor, CounterfactualMAPPO)
    if calibration != "none" and method == "counterfactual":
        policy_class = CalibratedMapMAPPO
    model = QMIX(config, seed, dict(protocol["qmix"])) if method == "qmix" else policy_class(config, seed, mode=method)
    if actor != "flat":
        use_candidate_scorer(model, config, seed)
    teacher = TimedRouteTeacher(study.train_cases, study.worlds) if actor == "map-refine" else None
    test = lambda policy: evaluate_cases(study.validation, study.worlds, policy)
    evaluations = [{"baseline": "geometric", **test(geometric)}, {"episodes": 0, **test(model.act)}]
    print(f"{method}: {json.dumps(evaluations)}", flush=True)
    with (directory / "rounds.jsonl").open("w", encoding="utf-8", buffering=1) as journal:
        def monitor(steps, training):
            episodes = training["episodes"]
            assert len(env.unshaped_returns) == episodes
            row = {"episodes": episodes, "joint_steps": steps,
                   "mean_unshaped_reward": mean(env.unshaped_returns[-BATCH_SIZE:]),
                   "mean_shaped_reward": mean(training["episode_rewards"])}
            if teacher is not None and (episodes == BATCH_SIZE or episodes % EVALUATION_INTERVAL == 0):
                row["teacher"] = teacher.improve(model)
            if episodes % EVALUATION_INTERVAL == 0:
                result = {"episodes": episodes, **test(model.act)}
                row["validation"] = result
                evaluations.append(result)
                print(f"{method}: {json.dumps(result)}", flush=True)
            if calibration != "none":
                if method == "counterfactual":
                    if calibration == "early-calibrated":
                        model.policy_temperature = calibrated_value(episodes, 1.0, 0.20, 160, 360)
                    else:
                        model.policy_temperature = calibrated_value(episodes, 1.0, 0.25)
                    row["next_policy_temperature"] = model.policy_temperature
                elif method == "qmix":
                    floor = 0.02 if calibration == "tail-calibrated" else 0.01
                    model.settings["final_epsilon"] = calibrated_value(episodes, protocol["qmix"]["final_epsilon"], floor)
                    row["next_final_epsilon"] = model.settings["final_epsilon"]
            write_json_line(journal, row)

        if method == "qmix":
            metadata = model.train(env, max_episodes=episodes_budget, episodes_per_round=BATCH_SIZE, on_progress=monitor)
        else:
            metadata = model.train(env, max_episodes=episodes_budget, episodes_per_update=BATCH_SIZE,
                                   on_update=lambda _, steps, training: monitor(steps, training))
    if method == "qmix":
        torch.save({"agent": model.agent.state_dict(), "mixer": model.mixer.state_dict(), "training": metadata},
                   directory / "final.pt")
    else:
        model.save(directory / "final.pt", metadata)
    write_json(directory / "summary.json", {"method": method, "actor": actor, "scenario": scenario,
                                             "seed": seed, "episodes": episodes_budget,
                                             "calibration": calibration,
                                             "progress_weight": PROGRESS_WEIGHT,
                                             "navigation_logit_weight": NAVIGATION_LOGIT_WEIGHT,
                                             "teacher_trajectories": teacher.total_trajectories if teacher else 0,
                                             "training": metadata, "validation": evaluations})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--actor", choices=("flat", "shared", "shared-td", "shared-target", "map-target", "map-refine"),
                        default="flat")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--scenario", choices=("continuous", "service"), default="continuous")
    parser.add_argument("--calibration", choices=("none", "tail-calibrated", "early-calibrated", "tail-epsilon-001",
                                                  "control-replay"),
                        default="none")
    args = parser.parse_args()
    if args.episodes <= 0 or args.episodes % EVALUATION_INTERVAL:
        parser.error(f"--episodes must be a positive multiple of {EVALUATION_INTERVAL}")
    if args.actor in ("shared-td", "shared-target", "map-target", "map-refine") and args.method != "counterfactual":
        parser.error("The counterfactual actor variants require the counterfactual policy")
    valid_calibration = ((args.method == "counterfactual" and args.actor == "map-refine"
                          and args.calibration in ("early-calibrated", "tail-calibrated"))
                         or (args.method == "qmix" and args.calibration in ("tail-calibrated", "tail-epsilon-001"))
                         or (args.method in ("mappo", "ippo") and args.calibration == "control-replay"))
    if args.calibration != "none" and not valid_calibration:
        parser.error("Calibrated runs require the map-refinement policy or QMIX")
    train(args.method, args.actor, args.episodes, args.scenario, args.calibration)
