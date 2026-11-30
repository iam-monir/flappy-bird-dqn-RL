# Flappy Bird AI using Deep Q-Network (DQN)

A reinforcement learning minor project in which an agent learns to play **Flappy Bird** from scratch using a **Deep Q-Network (DQN)** built with PyTorch and the [Gymnasium](https://gymnasium.farama.org/) interface.

## Features

- DQN with a **policy network** and a separate **target network**
- **Experience Replay** buffer (FIFO) for stable, decorrelated training
- **Epsilon-greedy** exploration with per-episode decay
- Hyperparameters kept in a single `parameters.yaml` file
- Automatic saving of the **best model** and a training log
- Automatic GPU support (CUDA / Apple MPS), falling back to CPU
- Manual play mode (`game_flappy_bird.py`) to try the game yourself

## Project Structure

```
.
├── agent.py                # Training / testing loop and DQN optimization
├── dqn.py                  # Neural network (Q-function approximator)
├── experience_replay.py    # Replay memory
├── game_flappy_bird.py     # Play the game manually with the SPACE key
├── parameters.yaml         # Hyperparameters
├── requirements.txt        # Python dependencies
└── runs/                   # Saved model (.pt) and training log (created automatically)
```

## How It Works

1. The agent observes the environment state (12 values, with `use_lidar=False`).
2. With probability `epsilon` it explores (random action); otherwise it picks the action with the highest Q-value from the policy network.
3. Each transition `(state, action, next_state, reward, done)` is stored in the replay memory.
4. A random mini-batch is sampled and the policy network is trained to minimise the MSE between its Q-values and the target:

   `target = reward + γ · max Q_target(next_state) · (1 − done)`

5. The target network is periodically synchronised with the policy network.
6. Whenever an episode produces a new best reward, the model is saved to `runs/`.

**Network architecture:** `Linear(12 → 256) → ReLU → Linear(256 → 2)`  
**Actions:** `0` = do nothing, `1` = flap

## Installation

```bash
git clone https://github.com/iam-monir/flappy-bird-dqn-RL.git
cd <flappy-bird-dqn-RL>

# (recommended) create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
```

> For GPU training, install the matching PyTorch build from <https://pytorch.org/get-started/locally/>.

## Usage

**Train the agent**

```bash
python agent.py flappybirdv0 --train
```

Progress is printed after every episode. The best model is saved to `runs/flappybirdv0.pt` and best-reward entries are appended to `runs/flappybirdv0.log`. Stop training at any time with `Ctrl + C`.

**Watch the trained agent play**

```bash
python agent.py flappybirdv0
```

**Play manually** (press `SPACE` to flap)

```bash
python game_flappy_bird.py
```

## Hyperparameters

Defined in `parameters.yaml`:

| Parameter            | Value  | Description                                   |
|----------------------|--------|-----------------------------------------------|
| `alpha`              | 0.001  | Learning rate (Adam)                          |
| `gamma`              | 0.99   | Discount factor                               |
| `epsilon_init`       | 1      | Initial exploration rate                      |
| `epsilon_min`        | 0.05   | Minimum exploration rate                      |
| `epsilon_decay`      | 0.9995 | Multiplicative decay per episode              |
| `replay_memory_size` | 100000 | Replay buffer capacity                        |
| `mini_batch_size`    | 32     | Batch size for each optimization step         |
| `network_sync_rate`  | 10     | Steps between target network updates          |
| `reward_threshold`   | 1000   | Episode ends once this reward is reached      |

To experiment, add a new block to `parameters.yaml` and pass its name as the first argument to `agent.py`.

## Tech Stack

- Python 3
- PyTorch
- Gymnasium + [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium)
- PyYAML, Pygame

## Possible Improvements

- Double DQN / Dueling DQN
- Prioritized Experience Replay
- Reward plots (e.g. with Matplotlib or TensorBoard)
- Hyperparameter search

## License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

## Author

**MD MONIRUZZAMAN MONIR** – [GitHub](https://github.com/iam-monir)
