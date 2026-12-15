"""Feed-forward QMIX for shared-map discrete UAV control."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .counterfactual_mappo import _network, navigation_prior


class MonotonicMixer(nn.Module):
    def __init__(self, state_size, agents, width):
        super().__init__()
        self.agents, self.width = agents, width
        self.input_weights = nn.Linear(state_size, agents * width)
        self.input_bias = nn.Linear(state_size, width)
        self.output_weights = nn.Linear(state_size, width)
        self.output_bias = nn.Sequential(nn.Linear(state_size, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, values, states):
        first = self.input_weights(states).abs().reshape(-1, self.agents, self.width)
        hidden = F.elu(values.unsqueeze(1).bmm(first).squeeze(1) + self.input_bias(states))
        last = self.output_weights(states).abs()
        return (hidden * last).sum(dim=-1) + self.output_bias(states).squeeze(-1)


@dataclass(frozen=True)
class QObservation:
    local: np.ndarray
    state: np.ndarray
    active: np.ndarray
    mask: np.ndarray
    prior: np.ndarray


class QMIX:
    def __init__(self, config, seed, settings):
        self.settings = settings
        self.training = config["training"]
        self.gamma = self.training["gamma"]
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(config["reproducibility"]["blas_threads"])
        observation = config["observation"]
        actions = config["motion"]["action_count"]
        self.agent = _network(observation["actor_input_dim"], actions, self.training,
                              self.training["actor_output_init_gain"])
        self.target_agent = _network(observation["actor_input_dim"], actions, self.training,
                                     self.training["actor_output_init_gain"])
        mixer_args = (observation["critic_input_dim"], len(config.tasks), settings["mixer_width"])
        self.mixer, self.target_mixer = MonotonicMixer(*mixer_args), MonotonicMixer(*mixer_args)
        self.target_agent.requires_grad_(False)
        self.target_mixer.requires_grad_(False)
        self._sync_target()
        self.parameters = [*self.agent.parameters(), *self.mixer.parameters()]
        self.optimizer = torch.optim.Adam(self.parameters, lr=settings["learning_rate"],
                                          betas=tuple(self.training["adam_betas"]), eps=self.training["adam_epsilon"])
        self.max_step_m = float(config["scene"]["voxel_edge_m"]
                                * np.linalg.norm(config["motion"]["action_offsets"], axis=1).max())
        self.navigation_scale = self.training.get("navigation_logit_weight", 0.0) / self.max_step_m
        self.navigation_slack = self.training.get("navigation_slack_m", 0.0)
        self.epsilon = config["numerics"]["normalization_epsilon"]

    def _sync_target(self):
        self.target_agent.load_state_dict(self.agent.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def _observe(self, observation):
        mask = observation.action_mask
        prior = np.zeros(mask.shape, dtype=np.float32)
        if self.navigation_scale:
            bias, _ = navigation_prior(torch.as_tensor(observation.policy_navigation_m), torch.as_tensor(mask),
                                       torch.as_tensor(observation.arrival_spare_cycles), scale=self.navigation_scale,
                                       max_step_m=self.max_step_m, slack_m=self.navigation_slack, epsilon=self.epsilon)
            prior = bias.float().numpy()
        return QObservation(observation.local, observation.state, observation.active, mask, prior)

    @staticmethod
    def _greedy(values, mask):
        return values.masked_fill(~mask, -torch.inf).argmax(dim=-1)

    def _act(self, observation):
        values = self.agent(torch.as_tensor(observation.local)) + torch.as_tensor(observation.prior)
        return self._greedy(values, torch.as_tensor(observation.mask)).numpy()

    @torch.no_grad()
    def act(self, observation):
        return self._act(self._observe(observation))

    @torch.no_grad()
    def _sample(self, observation, epsilon):
        actions = self._act(observation)
        explore = observation.active & (self.rng.random(len(actions)) < epsilon)
        for index in np.flatnonzero(explore):
            actions[index] = self.rng.choice(np.flatnonzero(observation.mask[index]))
        return actions

    @staticmethod
    def _batch(observations):
        return tuple(torch.as_tensor(np.stack([getattr(row, key) for row in observations]))
                     for key in ("local", "state", "active", "mask", "prior"))

    def update(self, samples):
        current, actions, rewards, following, terminated = zip(*samples, strict=True)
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
            target = torch.as_tensor(rewards, dtype=joint.dtype) + self.gamma * continuation
        loss = F.smooth_l1_loss(joint, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters, self.training["max_gradient_norm"])
        self.optimizer.step()
        return float(loss.item())

    def train(self, environment, steps=None, *, max_episodes=None, episodes_per_round=8,
              on_progress=None, progress_interval=1024):
        budget = max_episodes if steps is None else steps
        if (steps is None) == (max_episodes is None) or budget <= 0 or episodes_per_round <= 0:
            raise ValueError("QMIX requires one positive training budget and a positive round size")
        settings = self.settings
        replay = deque(maxlen=settings["replay_capacity"])
        observation = self._observe(environment.reset())
        step = episode_steps = updates = episodes = 0
        episode_reward = 0.0
        episode_rewards = []
        losses = []
        progress = 0
        while progress < budget:
            step += 1
            fraction = min((step - 1) / settings["exploration_steps"], 1.0)
            epsilon = 1.0 + fraction * (settings["final_epsilon"] - 1.0)
            actions = self._sample(observation, epsilon)
            transition = environment.step(actions)
            following = self._observe(transition.observation)
            replay.append((observation, actions, transition.reward, following, transition.terminated))
            episode_steps += 1
            episode_reward += transition.reward
            if step >= settings["warmup_steps"] and step % settings["train_every_steps"] == 0:
                indices = self.rng.choice(len(replay), size=settings["batch_size"], replace=False)
                losses.append(self.update([replay[index] for index in indices]))
                updates += 1
                if updates % settings["target_sync_updates"] == 0:
                    self._sync_target()
            episode_end = transition.terminated or episode_steps >= self.training["episode_step_cap"]
            if episode_end:
                episodes += 1
                if max_episodes is not None:
                    episode_rewards.append(episode_reward)
                if episodes != max_episodes:
                    following = self._observe(environment.reset())
                episode_steps = 0
                episode_reward = 0.0
            observation = following
            if max_episodes is None:
                report = step % progress_interval == 0 or step == steps
            else:
                report = episode_end and (episodes % episodes_per_round == 0 or episodes == max_episodes)
            if report:
                stats = {"optimizer_updates": updates, "epsilon": epsilon,
                         "mean_td_loss": float(np.mean(losses)) if losses else None}
                if max_episodes is not None:
                    stats.update(episodes=episodes, episode_rewards=episode_rewards)
                if on_progress is not None:
                    on_progress(step, stats)
                episode_rewards = []
                losses.clear()
            progress = episodes if steps is None else step
        summary = {"joint_steps": step, "optimizer_updates": updates}
        if max_episodes is not None:
            summary["episodes"] = episodes
        return summary
