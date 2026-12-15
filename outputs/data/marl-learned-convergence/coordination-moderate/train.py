"""Compare four learners under a common worst-link service objective."""

import argparse
from collections import deque
from dataclasses import replace
import json
from pathlib import Path
import runpy
from statistics import mean

import numpy as np
import torch

from cltraj.config import parameter_variant
from cltraj.evaluation import evaluate_policy
from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO
from cltraj.policies.geodesic import act as geometric
from cltraj.policies.qmix import QMIX
from cltraj.policies.trajectory_refinement import TrajectoryRefinement
from cltraj.records import write_json, write_json_line
from cltraj.study import Study


HERE = Path(__file__).resolve().parent
INHERITED = Path("outputs/data/marl-learned-convergence/calibrated/train.py")
BASE = runpy.run_path(str(INHERITED))
METHODS = ("counterfactual", "mappo", "qmix", "ippo")
EPISODES = 480
BATCH = 8
EVALUATION_INTERVAL = 80
RATE_REQUIREMENT_BPS = 4e6
WORST_LINK_WEIGHT = 2.0
TEACHER_REFRESH = 64
TEACHER_EPOCHS = 3


class WorstLinkCost:
    def evaluate_endpoints(self, voxels, active):
        service, peb, scores, cost = super().evaluate_endpoints(voxels, active)
        limits = self.config["fingerprint"]
        rate_margin = service.rate_bps / limits["required_rate_bps"]
        with np.errstate(divide="ignore"):
            positioning_margin = limits["required_peb_m"] / peb
        shortfall = np.maximum(1.0 - np.minimum(rate_margin, positioning_margin), 0.0)
        bottleneck = np.max(np.where(active, shortfall, 0.0), axis=-1)
        return service, peb, scores, cost + WORST_LINK_WEIGHT * bottleneck


class CoordinationEvaluation(WorstLinkCost, BASE["EvaluationEnvironment"]):
    pass


class CoordinationTraining(WorstLinkCost, BASE["ProgressEnvironment"]):
    pass


class CoordinationReference(WorstLinkCost, BASE["MapProgressEnvironment"]):
    pass


class TeamServiceState:
    def service_features(self, voxels, active):
        offline = self.world.offline
        radio = self.radio.service(offline.gains[voxels], active)
        distance = self.navigation[self.rows, voxels] / self.obs["navigation_scale_m"]
        scores = self.fingerprint.normalize(radio.rate_bps, offline.peb_m[voxels]) * active[..., None]
        return np.concatenate((distance, scores.reshape((*active.shape[:-1], -1)),
                               radio.load / self.agent_count), axis=-1).astype(np.float32)

    def critic_features(self, state):
        geometry = super().critic_features(state)
        return np.concatenate((geometry, self.service_features(state.voxels, state.active)))

    def _counterfactual_outcomes_at(self, state, destinations):
        rewards, indices, features = super()._counterfactual_outcomes_at(state, destinations)
        remaining = destinations[indices]
        active = state.active & (self.navigation[self.rows, remaining] > 0)
        if not len(indices):
            size = self.config["observation"]["critic_input_dim"]
            return rewards, indices, np.empty((0, size), dtype=np.float32)
        return rewards, indices, np.concatenate((features, self.service_features(remaining, active)), axis=-1)


class ContextualEvaluation(TeamServiceState, CoordinationEvaluation):
    pass


class ContextualTraining(TeamServiceState, CoordinationTraining):
    pass


class ContextualReference(TeamServiceState, CoordinationReference):
    pass


class CoordinatedServiceRecovery:
    def recovery_alternatives(self, state, destinations):
        alternatives = np.asarray(destinations)
        recover = np.zeros(len(alternatives), dtype=bool)
        if state.active.sum() < 2 or state.arrival is None or not any(state.arrival.actions[0]):
            return recover, None

        reserve = self.arrival_guard.planned_step(state.voxels, state.arrival).destinations
        endpoints = np.vstack((alternatives, reserve))
        active = np.broadcast_to(state.active, endpoints.shape)
        radio, peb, _, team_cost = self.evaluate_endpoints(endpoints, active)
        limits = self.config["fingerprint"]
        failed = (radio.rate_bps < limits["required_rate_bps"]) | (peb > limits["required_peb_m"])
        distance = self.navigation[self.rows, endpoints].mean(axis=-1)
        one_step_cost = team_cost + distance / self.config["scene"]["voxel_edge_m"]
        recover = np.any(failed[:-1] & active[:-1], axis=-1) & (one_step_cost[-1] + 1e-9 < one_step_cost[:-1])
        return recover, reserve

    def _resolve_motion(self, state, candidates, action_mask):
        safe, fallback, plan = super()._resolve_motion(state, candidates, action_mask)
        use_reserve, _ = self.recovery_alternatives(state, safe.destinations[None, :])
        if not use_reserve[0]:
            return safe, fallback, plan
        reserve = self.arrival_guard.planned_step(state.voxels, state.arrival)
        reserve = replace(reserve, intervention=safe.intervention)
        reserve, _, plan = self.arrival_guard.simulate(state.voxels, reserve, state.arrival)
        return reserve, True, plan

    def _counterfactual_destinations(self, state, candidates):
        destinations = super()._counterfactual_destinations(state, candidates)
        use_reserve, reserve = self.recovery_alternatives(state, destinations)
        if use_reserve.any():
            destinations[use_reserve] = reserve
        return destinations


class RecoveryReference(CoordinatedServiceRecovery, ContextualReference):
    pass


class RecoveryEvaluation(CoordinatedServiceRecovery, ContextualEvaluation):
    pass


class AnnealedMAPPO(CounterfactualMAPPO):
    policy_temperature = 1.0

    def _logits(self, local, mask, prior=None):
        return super()._logits(local, mask, prior) / self.policy_temperature


class BlendedCounterfactualMAPPO(BASE["CalibratedMapMAPPO"]):
    def _counterfactual_actor_advantage(self, samples, returns, rows, agents):
        local = super()._counterfactual_actor_advantage(samples, returns, rows, agents)
        baseline_values = np.asarray([sample.value for sample in samples])[rows]
        team = returns[rows] - baseline_values
        relative_scale = max(float(team.std()), self.epsilon) / max(float(local.std()), self.epsilon)
        return (0.35 * team + 0.65 * local * relative_scale).astype(np.float32)


class MultiStepQMIX(QMIX):
    demonstration_batch = None
    demonstration_weight = 0.0

    def update(self, samples):
        if self.gamma == 1:
            return super().update(samples)
        current, actions, rewards, following, terminated, horizons = zip(*samples, strict=True)
        local, state, active, _, prior = self._batch(current)
        actions = torch.as_tensor(np.stack(actions)).unsqueeze(-1)
        values = (self.agent(local) + prior).gather(-1, actions).squeeze(-1)
        joint = self.mixer(values.masked_fill(~active, 0.0), state)
        with torch.no_grad():
            local, state, active, mask, prior = self._batch(following)
            greedy = self._greedy(self.agent(local) + prior, mask).unsqueeze(-1)
            values = (self.target_agent(local) + prior).gather(-1, greedy).squeeze(-1)
            continuation = self.target_mixer(values.masked_fill(~active, 0.0), state)
            continuation = continuation.masked_fill(torch.as_tensor(terminated), 0.0)
            discount = self.gamma ** torch.as_tensor(horizons, dtype=joint.dtype)
            target = torch.as_tensor(rewards, dtype=joint.dtype) + discount * continuation
        loss = torch.nn.functional.smooth_l1_loss(joint, target)
        if self.demonstration_batch is not None and self.demonstration_weight:
            features, feasible, planned = self.demonstration_batch
            indices = self.rng.integers(len(planned), size=len(samples))
            logits = self.agent(features[indices]).masked_fill(~feasible[indices], -1e9)
            imitation = torch.nn.functional.cross_entropy(logits, planned[indices])
            loss = loss + self.demonstration_weight * imitation
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters, self.training["max_gradient_norm"])
        self.optimizer.step()
        return float(loss.item())

    def train(self, environment, *, max_episodes, episodes_per_round, on_progress):
        config = self.settings
        memory = deque(maxlen=config["replay_capacity"])
        pending = deque()
        observation = self._observe(environment.reset())
        episodes = episode_steps = step = updates = 0
        reward = 0.0
        returns = []

        def add_sample():
            current, actions, _, _, _ = pending[0]
            _, _, _, following, terminated = pending[-1]
            total = sum(self.gamma ** index * item[2] for index, item in enumerate(pending))
            sample = (current, actions, total, following, terminated)
            if self.gamma != 1:
                sample = (*sample, len(pending))
            memory.append(sample)
            pending.popleft()

        while episodes < max_episodes:
            step += 1
            fraction = min((step - 1) / config["exploration_steps"], 1.0)
            epsilon = 1.0 + fraction * (config["final_epsilon"] - 1.0)
            actions = self._sample(observation, epsilon)
            transition = environment.step(actions)
            following = self._observe(transition.observation)
            pending.append((observation, actions, transition.reward, following, transition.terminated))
            reward += transition.reward
            episode_steps += 1
            episode_end = transition.terminated or episode_steps == self.training["episode_step_cap"]
            if len(pending) == 5:
                add_sample()
            if episode_end:
                while pending:
                    add_sample()
            if step >= config["warmup_steps"] and step % config["train_every_steps"] == 0:
                indices = self.rng.choice(len(memory), size=config["batch_size"], replace=False)
                self.update([memory[index] for index in indices])
                updates += 1
                if updates % config["target_sync_updates"] == 0:
                    self._sync_target()
            observation = following
            if episode_end:
                episodes += 1
                returns.append(reward)
                if episodes % episodes_per_round == 0 or episodes == max_episodes:
                    on_progress(step, {"episodes": episodes, "episode_rewards": returns})
                    returns = []
                episode_steps = 0
                reward = 0.0
                if episodes != max_episodes:
                    observation = self._observe(environment.reset())
        return {"joint_steps": step, "optimizer_updates": updates, "episodes": episodes, "backup_steps": 5}


class JointRouteTeacher(BASE["TimedRouteTeacher"]):
    def __init__(self, cases, worlds, environment):
        self.environments = [environment(case, worlds.get(case)) for _, case in cases]
        self.hops = []
        self.total_trajectories = 0
        self.total_samples = 0
        self.batch = None

    def improve(self, model, episodes, *, epochs=TEACHER_EPOCHS, refresh=TEACHER_REFRESH):
        if self.batch is None or (refresh and episodes % refresh == 0):
            self.batch = self.demonstrations(model.act)
        if self.batch is None:
            return None
        local, mask, chosen = self.batch
        losses = []
        for _ in range(epochs):
            if isinstance(model, QMIX):
                logits = model.agent(local).masked_fill(~mask, -1e9)
                loss = torch.nn.functional.cross_entropy(logits, chosen)
                model.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.agent.parameters(), model.training["max_gradient_norm"])
                model.optimizer.step()
            else:
                logits = model._logits(local, mask)
                loss = torch.nn.functional.cross_entropy(logits, chosen)
                model._optimize(model.actor, model.actor_optimizer, loss)
            losses.append(float(loss.item()))
        return {"loss": mean(losses), "routes": self.total_trajectories, "labels": self.total_samples}


class FixedRouteTeacher(JointRouteTeacher):
    @torch.no_grad()
    def demonstrations(self, policy):
        features, masks, actions = [], [], []
        rewards = []
        for env in self.environments:
            observation = env.reset()
            planner = TrajectoryRefinement(env, geometric, sweeps=2)
            planner.prepare()
            if planner.positions is None:
                raise RuntimeError("Cannot certify a common demonstration route")
            reward = 0.0
            while not observation.terminated:
                chosen = planner(observation)
                active = observation.active
                features.append(observation.local[active])
                masks.append(observation.action_mask[active])
                actions.append(chosen[active])
                step = env.step(chosen)
                observation = step.observation
                reward += step.reward
            rewards.append(reward)
        self.total_trajectories = len(rewards)
        self.total_samples = sum(len(row) for row in actions)
        self.mean_route_reward = mean(rewards)
        return tuple(torch.as_tensor(np.concatenate(rows)) for rows in (features, masks, actions))


def configuration(contextual):
    source, protocol, config = BASE["experiment"]("service")
    config = parameter_variant(config, {"fingerprint": {"required_rate_bps": RATE_REQUIREMENT_BPS}})
    if contextual:
        observation = dict(config["observation"])
        observation["critic_input_dim"] += 3 * len(config.tasks) + len(config.stations)
        config = replace(config, parameters={**config.parameters, "observation": observation})
    return source, protocol, config


def evaluate(cases, worlds, policy, environment):
    rows = {}
    for name, case in cases:
        env = environment(case, worlds.get(case))
        result = evaluate_policy(case, env, policy)
        rows[name] = {"reward": -result["objective_cost_observed"], "cycles": result["joint_steps"],
                      "joint_pass": result["joint_service_pass_rate"], "all_arrived": result["all_arrived"]}
    return {"reward": mean(row["reward"] for row in rows.values()),
            "cycles": mean(row["cycles"] for row in rows.values()),
            "joint_pass": mean(row["joint_pass"] for row in rows.values()),
            "arrived": sum(row["all_arrived"] for row in rows.values()), "tasks": rows}


def train(method, contextual, recovery, multi_step, guided, fixed_guide, discounted, robust):
    variant = ("reinforced" if robust else "discounted" if discounted else "fixed-guide" if fixed_guide else
               "recovery" if recovery else
               "guided" if guided else "multi-step" if multi_step else
               "contextual" if contextual else "geometry")
    directory = HERE / variant / method
    directory.mkdir(parents=True, exist_ok=True)
    source, protocol, config = configuration(contextual)
    seed = protocol["seed"]
    study = Study(config, source["CACHE"], directory)
    counterfactual = method == "counterfactual"
    evaluation = RecoveryEvaluation if recovery else ContextualEvaluation if contextual else CoordinationEvaluation
    training = ContextualTraining if contextual else CoordinationTraining
    reference = RecoveryReference if recovery else ContextualReference if contextual else CoordinationReference
    tasks = BASE["RecordedTrainingTasks"](study.train_cases, study.worlds, seed, reference if counterfactual else training)
    if method == "qmix":
        learner = MultiStepQMIX if multi_step else QMIX
        settings = dict(protocol["qmix"])
        if discounted:
            settings.update(learning_rate=3e-4, target_sync_updates=300)
        model = learner(config, seed, settings)
        if discounted:
            model.gamma = 0.99
        if robust:
            model.demonstration_weight = 2.0
    else:
        policy = (BlendedCounterfactualMAPPO if robust else BASE["CalibratedMapMAPPO"] if counterfactual else AnnealedMAPPO)
        model = policy(config, seed, mode=method)
    BASE["use_candidate_scorer"](model, config, seed)
    teacher_environment = ContextualEvaluation if contextual else CoordinationEvaluation
    teacher_type = FixedRouteTeacher if fixed_guide else JointRouteTeacher
    teacher = teacher_type(study.train_cases, study.worlds, teacher_environment) if counterfactual or guided or fixed_guide else None
    validation = [{"baseline": "geometric", **evaluate(study.validation, study.worlds, geometric, teacher_environment)},
                  {"episodes": 0, **evaluate(study.validation, study.worlds, model.act, evaluation)}]
    print(f"{method} initial {validation[-1]['reward']:.2f} | geometric {validation[0]['reward']:.2f}", flush=True)

    with (directory / "rounds.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
        def report(steps, stats):
            episodes = stats["episodes"]
            assert len(tasks.unshaped_returns) == episodes
            row = {"episodes": episodes, "joint_steps": steps,
                   "mean_unshaped_reward": mean(tasks.unshaped_returns[-BATCH:]),
                   "mean_shaped_reward": mean(stats["episode_rewards"])}
            if teacher is not None:
                if fixed_guide:
                    row["teacher"] = teacher.improve(model, episodes, epochs=8, refresh=0)
                    if method == "qmix" and robust:
                        model.demonstration_batch = teacher.batch
                elif episodes % (2 * BATCH) == 0:
                    row["teacher"] = teacher.improve(model, episodes)
            if episodes % EVALUATION_INTERVAL == 0:
                measured = {"episodes": episodes, **evaluate(study.validation, study.worlds, model.act, evaluation)}
                row["validation"] = measured
                validation.append(measured)
                print(f"{method} {episodes} | validation {measured['reward']:.2f} | current rollout {row['mean_unshaped_reward']:.2f}",
                      flush=True)
            if method == "qmix":
                model.settings["final_epsilon"] = BASE["calibrated_value"](episodes, 0.05, 0.02, 160, 400)
                row["next_final_epsilon"] = model.settings["final_epsilon"]
            else:
                floor = 0.15 if robust else 0.35
                model.policy_temperature = BASE["calibrated_value"](episodes, 1.0, floor, 160, 400)
                row["next_policy_temperature"] = model.policy_temperature
            write_json_line(stream, row)

        if method == "qmix":
            metadata = model.train(tasks, max_episodes=EPISODES, episodes_per_round=BATCH, on_progress=report)
            torch.save({"agent": model.agent.state_dict(), "mixer": model.mixer.state_dict(), "training": metadata},
                       directory / "final.pt")
        else:
            metadata = model.train(tasks, max_episodes=EPISODES, episodes_per_update=BATCH,
                                   on_update=lambda _, steps, stats: report(steps, stats))
            model.save(directory / "final.pt", metadata)
    write_json(directory / "summary.json", {"method": method, "seed": seed, "episodes": EPISODES,
                                             "rate_requirement_bps": RATE_REQUIREMENT_BPS,
                                             "worst_link_weight": WORST_LINK_WEIGHT,
                                             "contextual_critic": contextual,
                                             "coordinated_service_recovery": recovery,
                                             "qmix_multi_step": multi_step,
                                             "qmix_discounted": discounted,
                                             "reinforced_training": robust,
                                             "guided_training": teacher is not None,
                                             "fixed_demonstrations": fixed_guide,
                                             "mean_demonstration_reward": teacher.mean_route_reward if fixed_guide else None,
                                             "teacher_routes": teacher.total_trajectories if teacher else 0,
                                             "teacher_labels": teacher.total_samples if teacher else 0,
                                             "training": metadata, "validation": validation})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--contextual", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--multi-step", action="store_true")
    parser.add_argument("--guided", action="store_true")
    parser.add_argument("--fixed-guide", action="store_true")
    parser.add_argument("--discounted", action="store_true")
    parser.add_argument("--robust", action="store_true")
    parser.add_argument("--regime", choices=("strong", "moderate"), default="strong")
    args = parser.parse_args()
    if args.regime == "moderate":
        HERE = HERE / "moderate"
        RATE_REQUIREMENT_BPS = 3e6
        WORST_LINK_WEIGHT = 0.75
    if args.recovery and not (args.contextual and args.method == "counterfactual"):
        parser.error("Coordinated recovery requires the contextual counterfactual policy")
    if args.multi_step and not (args.contextual and args.method == "qmix"):
        parser.error("Multi-step replay requires the contextual QMIX policy")
    if args.guided and not (args.contextual and not args.recovery and not args.fixed_guide):
        parser.error("The common teacher comparison requires contextual training")
    if args.fixed_guide and not args.contextual:
        parser.error("The fixed teacher requires contextual training")
    if args.discounted and not args.multi_step:
        parser.error("Discounted replay requires the multi-step QMIX policy")
    if args.robust and not (args.fixed_guide and (args.method == "counterfactual" or args.discounted)):
        parser.error("Reinforced training requires a fixed teacher and a counterfactual or discounted learner")
    train(args.method, args.contextual, args.recovery, args.multi_step, args.guided, args.fixed_guide, args.discounted,
          args.robust)
