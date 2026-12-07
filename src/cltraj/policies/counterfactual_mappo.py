"""用逐机反事实优势训练共享 Actor，并以实际轨迹回报训练集中 Critic。"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def generalized_advantages(rewards, values, next_values, episode_ends, gamma, decay):
    """Use the supplied bootstrap at truncation and break the trace across resets."""
    advantages = np.empty(len(rewards), dtype=np.float32)
    trace = 0.0
    for step in range(len(rewards) - 1, -1, -1):
        residual = rewards[step] + gamma * next_values[step] - values[step]
        trace = residual + gamma * decay * (not episode_ends[step]) * trace
        advantages[step] = trace
    return advantages


class ValueScale:
    def __init__(self, minimum_std):
        self.minimum_std = minimum_std
        self.count, self.mean, self.squared_error = 0, 0.0, 0.0

    @property
    def std(self):
        if not self.count:
            return 1.0
        return max(float(np.sqrt(self.squared_error / self.count)), self.minimum_std)

    def update(self, values):
        count = len(values)
        mean = float(values.mean())
        change = mean - self.mean
        total = self.count + count
        self.squared_error += float(np.square(values - mean).sum()) + change ** 2 * self.count * count / total
        self.mean += change * count / total
        self.count = total


def _network(inputs, outputs, settings, output_gain):
    if settings["activation"] != "relu":
        raise ValueError("MAPPO supports the configured ReLU MLP")
    layers = [nn.LayerNorm(inputs)] if settings["feature_layer_norm"] else []
    for width in settings["hidden_widths"]:
        layer = nn.Linear(inputs, width)
        nn.init.orthogonal_(layer.weight, settings["hidden_init_gain"])
        nn.init.constant_(layer.bias, settings["bias_initial_value"])
        layers.extend((layer, nn.ReLU()))
        if settings["hidden_layer_norm"]:
            layers.append(nn.LayerNorm(width))
        inputs = width
    output = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(output.weight, output_gain)
    nn.init.constant_(output.bias, settings["bias_initial_value"])
    return nn.Sequential(*layers, output)


@dataclass(frozen=True)
class Sample:
    observation: object
    actions: np.ndarray
    log_probability: np.ndarray
    value: float
    network_value: float
    reward: float
    next_value: float
    episode_end: bool
    counterfactual_baseline: np.ndarray
    counterfactual_values: np.ndarray | None = None


class CounterfactualMAPPO:
    def __init__(self, config, seed, device="cpu"):
        self.settings = config["training"]
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(config["reproducibility"]["blas_threads"])
        obs = config["observation"]
        self.max_step_m = float(
            config["scene"]["voxel_edge_m"] * np.linalg.norm(config["motion"]["action_offsets"], axis=1).max()
        )
        self.navigation_logit_scale = self.settings.get("navigation_logit_weight", 0.0) / self.max_step_m
        self.navigation_slack_m = self.settings.get("navigation_slack_m", 0.0)
        self.ranking_weight = self.settings.get("counterfactual_ranking_weight", 0.0)
        self.actor = _network(obs["actor_input_dim"], config["motion"]["action_count"], self.settings,
                              self.settings["actor_output_init_gain"]).to(self.device)
        self.critic = _network(obs["critic_input_dim"], 1, self.settings,
                               self.settings["critic_output_init_gain"]).to(self.device)
        self.masked_logit = config["numerics"]["masked_logit"]
        self.epsilon = config["numerics"]["normalization_epsilon"]
        self.value_scale = ValueScale(config["numerics"]["value_std_floor"])
        if self.settings["optimizer"] != "adam":
            raise ValueError("MAPPO supports the configured Adam optimizer")
        options = {"betas": tuple(self.settings["adam_betas"]), "eps": self.settings["adam_epsilon"],
                   "weight_decay": self.settings["weight_decay"]}
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.settings["actor_learning_rate"], **options)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.settings["critic_learning_rate"], **options)

    def _tensor(self, values):
        return torch.as_tensor(values, device=self.device)

    def _navigation_prior(self, navigation, mask, spare_cycles):
        if not self.navigation_slack_m:
            progress = torch.where(mask, navigation[..., :1] - navigation, 0.0)
            return progress.float() * self.navigation_logit_scale, mask

        shortest = navigation.masked_fill(~mask, torch.inf).amin(dim=-1, keepdim=True)
        gap = torch.where(mask, navigation - shortest, 0.0)
        spare_m = self._tensor(spare_cycles) * self.max_step_m
        slack = torch.minimum((navigation[..., :1] - shortest) / 2, shortest)
        slack = torch.minimum(slack.clamp(min=0, max=self.navigation_slack_m), spare_m)
        # Preserve at least half the best available progress inside the unpenalized set.
        penalty = (gap - slack).clamp_min(0)
        return -penalty * self.navigation_logit_scale, mask & (gap <= slack + self.epsilon)

    def _logits(self, local, mask, prior=None):
        logits = self.actor(local)
        if prior is not None:
            logits = logits + prior.to(dtype=logits.dtype)
        return logits.masked_fill(~mask, self.masked_logit)

    def _observation_logits(self, observation):
        mask = self._tensor(observation.action_mask)
        prior = None
        if self.navigation_logit_scale:
            prior, _ = self._navigation_prior(
                self._tensor(observation.policy_navigation_m), mask, observation.arrival_spare_cycles,
            )
        return self._logits(self._tensor(observation.local), mask, prior)

    @torch.no_grad()
    def act(self, observation):
        logits = self._observation_logits(observation)
        return logits.argmax(dim=-1).cpu().numpy()

    @torch.no_grad()
    def _sample_actions(self, observation):
        logits = self._observation_logits(observation)
        distribution = torch.distributions.Categorical(logits=logits)
        probabilities = distribution.probs.double().cpu().numpy()
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        actions = np.array([self.rng.choice(len(row), p=row) for row in probabilities], dtype=np.int64)
        return actions, distribution.log_prob(self._tensor(actions)).cpu().numpy(), probabilities

    @torch.no_grad()
    def value(self, observation):
        estimate = float(self.critic(self._tensor(observation.state)).item())
        return estimate * self.value_scale.std + self.value_scale.mean, estimate

    @torch.no_grad()
    def counterfactual_baseline(self, environment, state, observation, actions, probabilities,
                                actual_reward, actual_next_value, *, action_values=None):
        gamma = self.settings["gamma"]
        owners, alternatives, weights, rewards = [], [], [], []
        successor_rows, features = [], []
        active = np.flatnonzero(observation.active)
        baseline = np.zeros(len(actions), dtype=np.float64)
        actual_value = actual_reward + gamma * actual_next_value
        for agent in active:
            real_action = actions[agent]
            baseline[agent] = probabilities[agent, real_action] * actual_value
            if action_values is not None:
                action_values[agent, real_action] = actual_value
            for alternative in np.flatnonzero(observation.action_mask[agent]):
                if alternative == real_action:
                    continue
                candidates = actions.copy()
                candidates[agent] = alternative
                branch = environment.simulate(state, candidates, action_mask=observation.action_mask)
                if not branch.state.terminated:
                    successor_rows.append(len(rewards))
                    features.append(environment.critic_features(branch.state))
                owners.append(agent)
                if action_values is not None:
                    alternatives.append(alternative)
                weights.append(probabilities[agent, alternative])
                rewards.append(branch.reward)
        if rewards:
            branch_values = np.asarray(rewards)
            if features:
                normalized = self.critic(self._tensor(np.stack(features))).squeeze(-1).cpu().numpy()
                branch_values[successor_rows] += gamma * (normalized * self.value_scale.std + self.value_scale.mean)
            np.add.at(baseline, owners, np.asarray(weights) * branch_values)
            if action_values is not None:
                action_values[owners, alternatives] = branch_values
        return baseline, len(rewards)

    def _ranking_loss(self, logits, action_values, eligible):
        preferred = action_values.unsqueeze(-1) - action_values.unsqueeze(-2)
        pairs = eligible.unsqueeze(-1) & eligible.unsqueeze(-2)
        weights = torch.where(pairs, preferred.clamp_min(0), 0.0)
        logit_gaps = logits.unsqueeze(-1) - logits.unsqueeze(-2)
        return (weights * F.softplus(-logit_gaps)).sum() / weights.sum().clamp_min(self.epsilon)

    def _optimize(self, network, optimizer, loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), self.settings["max_gradient_norm"])
        optimizer.step()

    def update(self, samples):
        p = self.settings
        values = np.array([sample.value for sample in samples], dtype=np.float32)
        advantages = generalized_advantages(
            [sample.reward for sample in samples], values, [sample.next_value for sample in samples],
            [sample.episode_end for sample in samples], p["gamma"], p["gae_lambda"]
        )
        returns = advantages + values
        if p["value_normalization"]:
            self.value_scale.update(returns.astype(np.float64))
        target = self._tensor((returns - self.value_scale.mean) / self.value_scale.std).float()
        old_value = self._tensor(np.array([sample.network_value for sample in samples], dtype=np.float32))
        states = self._tensor(np.stack([sample.observation.state for sample in samples]))

        active = np.stack([sample.observation.active for sample in samples])
        rows, agents = np.nonzero(active)
        local = self._tensor(np.stack([sample.observation.local for sample in samples])[rows, agents])
        mask = self._tensor(np.stack([sample.observation.action_mask for sample in samples])[rows, agents])
        prior = None
        if self.navigation_logit_scale:
            navigation = self._tensor(np.stack([sample.observation.policy_navigation_m for sample in samples])[rows, agents])
            spare_cycles = np.asarray([sample.observation.arrival_spare_cycles for sample in samples])[rows, None]
            prior, eligible = self._navigation_prior(navigation, mask, spare_cycles)
        if self.ranking_weight:
            action_values = self._tensor(np.stack([sample.counterfactual_values for sample in samples])[rows, agents])
        actions = self._tensor(np.stack([sample.actions for sample in samples])[rows, agents])
        old_log = self._tensor(np.stack([sample.log_probability for sample in samples])[rows, agents])
        baseline = np.stack([sample.counterfactual_baseline for sample in samples])
        actor_advantage = (returns[rows] - baseline[rows, agents]).astype(np.float32)
        if p["advantage_normalization"]:
            actor_advantage = (actor_advantage - actor_advantage.mean()) / max(actor_advantage.std(), self.epsilon)
        actor_advantage = self._tensor(actor_advantage)

        epsilon = p["clip_epsilon"]
        actor_losses, critic_losses, entropies, ranking_losses = [], [], [], []
        for _ in range(p["ppo_epochs"]):
            actor_batches = np.array_split(self.rng.permutation(len(rows)), p["mini_batches_per_epoch"])
            critic_batches = np.array_split(self.rng.permutation(len(samples)), p["mini_batches_per_epoch"])
            for actor_ids, critic_ids in zip(actor_batches, critic_batches, strict=True):
                if len(actor_ids):
                    bias = prior[actor_ids] if prior is not None else None
                    logits = self._logits(local[actor_ids], mask[actor_ids], bias)
                    distribution = torch.distributions.Categorical(logits=logits)
                    ratio = (distribution.log_prob(actions[actor_ids]) - old_log[actor_ids]).exp()
                    adv = actor_advantage[actor_ids]
                    objective = torch.minimum(ratio * adv, ratio.clamp(1 - epsilon, 1 + epsilon) * adv)
                    entropy = distribution.entropy().mean()
                    loss = -objective.mean()
                    actor_loss = loss - p["entropy_coefficient"] * entropy
                    if self.ranking_weight:
                        ranking = self._ranking_loss(logits, action_values[actor_ids], eligible[actor_ids])
                        actor_loss = actor_loss + self.ranking_weight * ranking
                        ranking_losses.append(float(ranking.item()))
                    self._optimize(self.actor, self.actor_optimizer, actor_loss)
                    actor_losses.append(float(loss.item()))
                    entropies.append(float(entropy.item()))
                if len(critic_ids):
                    prediction = self.critic(states[critic_ids]).squeeze(-1)
                    expected = target[critic_ids]
                    error = self._value_error(prediction, expected)
                    if p["clipped_value_loss"]:
                        before = old_value[critic_ids]
                        clipped = before + (prediction - before).clamp(-epsilon, epsilon)
                        error = torch.maximum(error, self._value_error(clipped, expected))
                    loss = error.mean()
                    self._optimize(self.critic, self.critic_optimizer, p["value_loss_coefficient"] * loss)
                    critic_losses.append(float(loss.item()))
        stats = {"actor_loss": float(np.mean(actor_losses)), "critic_loss": float(np.mean(critic_losses)),
                 "entropy": float(np.mean(entropies)), "actor_samples": len(rows)}
        if ranking_losses:
            stats["counterfactual_ranking_loss"] = float(np.mean(ranking_losses))
        return stats

    def _value_error(self, estimate, target):
        if self.settings["use_huber_loss"]:
            return F.huber_loss(estimate, target, reduction="none", delta=self.settings["huber_delta"])
        return 0.5 * (estimate - target).square()

    def train(self, environment, *, max_steps=None, on_update=None):
        settings = self.settings
        budget = settings["total_joint_steps"] if max_steps is None else max_steps
        if budget <= 0:
            raise ValueError("Training requires a positive joint-step budget")
        consumed, update, episode_step = 0, 0, 0
        total_branches, total_branch_seconds = 0, 0.0
        observation = environment.reset()
        if observation.terminated:
            raise ValueError("The initial task is already complete")
        while consumed < budget:
            rollout = []
            branches, branch_seconds = 0, 0.0
            for _ in range(min(settings["rollout_steps_per_update"], budget - consumed)):
                before = environment.snapshot()
                actions, log_probability, probabilities = self._sample_actions(observation)
                value, network_value = self.value(observation)
                transition = environment.step(actions)
                episode_step += 1
                consumed += 1
                truncated = not transition.terminated and episode_step == settings["episode_step_cap"]
                next_value = 0.0 if transition.terminated else self.value(transition.observation)[0]
                episode_end = transition.terminated or truncated
                started = perf_counter()
                action_values = np.zeros(probabilities.shape, dtype=np.float32) if self.ranking_weight else None
                baseline, count = self.counterfactual_baseline(
                    environment, before, observation, actions, probabilities, transition.reward, next_value,
                    action_values=action_values,
                )
                branches += count
                branch_seconds += perf_counter() - started
                rollout.append(Sample(observation, actions, log_probability, value, network_value,
                                      transition.reward, next_value, episode_end, baseline, action_values))
                observation = environment.reset() if episode_end else transition.observation
                if episode_end:
                    episode_step = 0
            update += 1
            stats = self.update(rollout)
            total_branches += branches
            total_branch_seconds += branch_seconds
            stats.update(counterfactual_branches=branches, counterfactual_seconds=branch_seconds)
            if settings["linear_lr_decay"]:
                fraction = 1 - consumed / budget
                self.actor_optimizer.param_groups[0]["lr"] = settings["actor_learning_rate"] * fraction
                self.critic_optimizer.param_groups[0]["lr"] = settings["critic_learning_rate"] * fraction
            if on_update is not None:
                on_update(update, consumed, stats)
        return {"joint_steps": consumed, "updates": update, "counterfactual_branches": total_branches,
                "counterfactual_seconds": total_branch_seconds}

    def save(self, path, summary):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "value_scale": vars(self.value_scale), "training": summary}, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.value_scale.__dict__.update(checkpoint["value_scale"])
        return checkpoint["training"]
