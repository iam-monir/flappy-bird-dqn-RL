import argparse
import itertools
import os
import random

import flappy_bird_gymnasium  # noqa: F401  (env register করার জন্য দরকার)
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from dqn import DQN
from experience_replay import ReplayMemory

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)


class Agent:
    def __init__(self, param_set):
        self.param_set = param_set

        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.env_id = params.get("env_id", "FlappyBird-v0")

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]

        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")

    def run(self, is_training=True, render=False):
        # use_lidar=False দিলে observation 12টি হয় (ডিফল্টে lidar থাকলে 180)
        env = gym.make(
            self.env_id,
            render_mode="human" if render else None,
            use_lidar=False,
        )

        num_states = env.observation_space.shape[0]  # input dim
        num_actions = env.action_space.n  # output dim

        policy_dqn = DQN(num_states, num_actions).to(device)

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init

            target_dqn = DQN(num_states, num_actions).to(device)
            # policy -> target এ weight ও bias কপি
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps = 0
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            best_reward = float("-inf")
        else:
            # সেরা policy লোড
            policy_dqn.load_state_dict(
                torch.load(self.MODEL_FILE, map_location=device)
            )
            policy_dqn.eval()
            epsilon = 0.0

        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)

            episode_reward = 0.0
            done = False

            while not done and episode_reward < self.reward_threshold:
                if is_training and random.random() < epsilon:
                    # explore
                    action = torch.tensor(
                        env.action_space.sample(), dtype=torch.long, device=device
                    )
                else:
                    # exploit
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze(0).argmax()

                next_state, reward, terminated, truncated, _ = env.step(action.item())
                done = terminated or truncated
                episode_reward += reward

                next_state = torch.tensor(next_state, dtype=torch.float, device=device)
                reward_t = torch.tensor(reward, dtype=torch.float, device=device)

                if is_training:
                    memory.append((state, action, next_state, reward_t, done))
                    steps += 1

                    # প্রতি step এ train
                    if len(memory) > self.mini_batch_size:
                        mini_batch = memory.sample(self.mini_batch_size)
                        self.optimize(mini_batch, policy_dqn, target_dqn)

                        # target network sync
                        if steps > self.network_sync_rate:
                            target_dqn.load_state_dict(policy_dqn.state_dict())
                            steps = 0

                state = next_state

            print(
                f"episode={episode + 1} total reward={episode_reward} "
                f"epsilon={epsilon:.4f}"
            )

            if is_training:
                # epsilon decay (প্রতি episode শেষে)
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                if episode_reward > best_reward:
                    log_msg = f"best reward = {episode_reward} for episode={episode + 1}"
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")

                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # experiences এর batch
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations, dtype=torch.float, device=device)

        # target Q-value; terminated হলে ভবিষ্যৎ মান 0
        with torch.no_grad():
            target_q = (
                rewards
                + (1 - terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]
            )

        # বর্তমান policy থেকে Q-value
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze(dim=1)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or test model.")
    parser.add_argument("hyperparameters", help="parameters.yaml এর key, যেমন flappybirdv0")
    parser.add_argument("--train", help="Training mode", action="store_true")
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)
