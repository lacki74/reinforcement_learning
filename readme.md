# Atari Pong RL Training Framework - Explanation

## Overview

I've created a modular Python program (`atari_pong_modular.py`) that allows you to train and test different reinforcement learning algorithms on Atari Pong. The program supports **PPO**, **DQN**, and **A2C** algorithms with video recording capabilities.

---

## How to Use

### Installation
```bash
pip install -r requirements_atari.txt
```

### Training Examples
```bash
# Train with PPO (default) for 100,000 steps
python atari_pong_modular.py --algorithm PPO --train --timesteps 100000

# Train with DQN for 500,000 steps
python atari_pong_modular.py --algorithm DQN --train --timesteps 500000

# Train with A2C using 4 parallel environments
python atari_pong_modular.py --algorithm A2C --train --n-envs 4
```

### Testing Examples
```bash
# Test the best PPO model with video recording
python atari_pong_modular.py --algorithm PPO --test --record

# Test without rendering (faster)
python atari_pong_modular.py --algorithm DQN --test --no-render --episodes 10

# Test a specific model file
python atari_pong_modular.py --algorithm PPO --test --model models/PPO_pong_20240101/best_model
```

### Train AND Test
```bash
python atari_pong_modular.py --algorithm PPO --train --test --record --timesteps 200000
```

---

## Code Structure Explained

### 1. **Configuration Class** (`Config`)
```python
class Config:
    ENV_ID = "ALE/Pong-v5"
    FRAME_SKIP = 4        # Skip 4 frames per action (faster training)
    FRAME_STACK = 4       # Stack 4 frames (gives agent motion info)
    ...
```
- Centralized configuration for easy experimentation
- Algorithm-specific hyperparameters for PPO, DQN, A2C

### 2. **Environment Creation**

#### `make_atari_env()`
Creates a single Atari environment with preprocessing:
- **Frame Skipping**: Repeat each action for 4 frames (faster training)
- **Grayscale**: Convert to grayscale (84x84 pixels)
- **Resize**: Reduce image size for faster processing

#### `make_vec_env()`
Creates a vectorized environment:
- **Parallelization**: Run multiple environments simultaneously
- **Frame Stacking**: Stack 4 consecutive frames so the agent can perceive motion (e.g., ball direction)
- **Image Transpose**: Arrange dimensions for PyTorch (channels first)

### 3. **Algorithm Factory**

#### `get_algorithm_class()`
Factory pattern to dynamically select the algorithm:
```python
algorithms = {"PPO": PPO, "DQN": DQN, "A2C": A2C}
```
This makes adding new algorithms trivial.

### 4. **Training Function** (`train()`)

Key features:
1. **Creates training and evaluation environments**
2. **Initializes the model** with algorithm-specific hyperparameters
3. **Sets up callbacks**:
   - `EvalCallback`: Periodically evaluates and saves the best model
   - `CheckpointCallback`: Saves checkpoints during training
4. **Trains with progress bar**
5. **Saves the final model**

### 5. **Testing Function** (`test()`)

Key features:
1. **Loads a trained model**
2. **Handles frame stacking manually** for the test environment
3. **Optional video recording** using Gymnasium's `RecordVideo` wrapper
4. **Reports episode rewards and lengths**

---

## Algorithm Comparison

| Algorithm | Best For | Key Characteristics |
|-----------|----------|---------------------|
| **PPO** | General purpose | Stable, sample-efficient, good default choice |
| **DQN** | Discrete actions | Uses replay buffer, good for Atari |
| **A2C** | Faster training | Simpler than PPO, less stable |

### Recommended Settings for Pong

- **PPO**: 500K-1M timesteps for good performance
- **DQN**: 1-2M timesteps (needs more samples)
- **A2C**: 500K-1M timesteps

---

## Key Concepts

### Why Frame Stacking?
In Pong, a single frame doesn't tell you which direction the ball is moving. By stacking 4 consecutive frames, the agent can infer motion.

### Why Frame Skipping?
Taking an action every single frame (60 FPS) is inefficient. Frame skipping repeats each action for 4 frames, making training 4x faster without losing important information.

### Why Vectorized Environments?
Running 8 environments in parallel collects 8x more experience per step, dramatically speeding up training.

---

## Output Files

```
projects/
├── models/
│   ├── PPO_best/best_model.zip    # Best model during training
│   ├── checkpoints/               # Periodic checkpoints
│   └── PPO_pong_20240101.zip      # Final trained model
├── logs/                          # TensorBoard logs
└── videos/
    └── PPO_20240101_123456/       # Recorded test videos
        ├── pong_PPO-episode-0.mp4
        └── pong_PPO-episode-1.mp4
```

### View TensorBoard Logs
```bash
tensorboard --logdir logs
```

---

## TensorBoard Logs Explained

TensorBoard provides real-time visualization of training progress. After running `tensorboard --logdir logs`, open http://localhost:6006 in your browser.

### Metrics Categories

#### 1. **rollout/** - Episode Statistics (Default SB3 Logging)
| Metric | Description | What to Look For |
|--------|-------------|------------------|
| `ep_len_mean` | Average episode length | Should stabilize as agent learns |
| `ep_rew_mean` | Average episode reward | **Most important!** Should increase over time |

#### 2. **train/** - Training Metrics
| Metric | Description | What to Look For |
|--------|-------------|------------------|
| `entropy_loss` | Exploration entropy (PPO/A2C) | Should decrease slowly (agent becomes more confident) |
| `policy_loss` | Policy gradient loss | Should decrease and stabilize |
| `value_loss` | Value function loss | Should decrease over time |
| `approx_kl` | KL divergence (PPO) | Should stay small (~0.01-0.02) |
| `clip_fraction` | Fraction of clipped updates (PPO) | ~0.1-0.2 is healthy |
| `explained_variance` | How well value function predicts returns | Should approach 1.0 |
| `learning_rate` | Current learning rate | May decrease if scheduled |
| `loss` | Total loss | Should decrease |
| `n_updates` | Number of gradient updates | Increases over time |

#### 3. **time/** - Timing Statistics
| Metric | Description |
|--------|-------------|
| `fps` | Frames per second (training speed) |
| `iterations` | Number of training iterations |
| `time_elapsed` | Total training time in seconds |
| `total_timesteps` | Total environment steps taken |

#### 4. **episode/** - Custom Episode Metrics (Our Callback)
| Metric | Description |
|--------|-------------|
| `reward` | Individual episode reward |
| `length` | Individual episode length |
| `reward_mean_100` | Rolling mean over last 100 episodes |
| `reward_std_100` | Rolling std over last 100 episodes |
| `reward_min_100` | Min reward in last 100 episodes |
| `reward_max_100` | Max reward in last 100 episodes |

#### 5. **pong/** - Pong-Specific Metrics (Our Callback)
| Metric | Description | What to Look For |
|--------|-------------|------------------|
| `win_rate` | Percentage of games won | Should increase toward 1.0 |
| `total_wins` | Cumulative wins | Should increase faster over time |
| `total_losses` | Cumulative losses | Growth should slow down |

#### 6. **eval/** - Evaluation Metrics (from EvalCallback)
| Metric | Description |
|--------|-------------|
| `mean_reward` | Mean reward during evaluation |
| `mean_ep_length` | Mean episode length during evaluation |

#### 7. **progress/** - Training Progress (Our Callback)
| Metric | Description |
|--------|-------------|
| `completion_pct` | Percentage of training completed |
| `timesteps` | Current timestep count |

---

### Understanding Pong Training Progress

**Typical training curve for PPO on Pong:**

```
Timesteps    | ep_rew_mean | Interpretation
-------------|-------------|----------------
0-100K       | -21 to -18  | Agent moves randomly, loses badly
100K-300K    | -15 to -5   | Learning to track ball, still losing
300K-500K    | -5 to +5    | Competitive, winning some points
500K-800K    | +5 to +15   | Winning more than losing
800K-1M+     | +15 to +21  | Dominating, rarely loses
```

### Key Graphs to Monitor

1. **`rollout/ep_rew_mean`** - Primary success metric
   - Starts around -21 (losing every point)
   - Target: +15 to +21 (winning most/all points)

2. **`train/entropy_loss`** - Exploration vs Exploitation
   - High early = exploring many actions
   - Decreases as agent becomes confident

3. **`train/explained_variance`** - Value function quality
   - Should approach 1.0 (perfect prediction)
   - If negative, value function is worse than random

4. **`pong/win_rate`** - Easy to understand progress
   - 0.0 = never wins
   - 0.5 = wins half
   - 1.0 = always wins

### TensorBoard Tips

```bash
# View multiple runs side by side
tensorboard --logdir logs

# Compare different algorithms
tensorboard --logdir logs --reload_interval 30

# Smooth noisy curves (in TensorBoard UI)
# Use the "Smoothing" slider (0.6-0.9 works well)
```

### Example: Interpreting a Training Run

If you see:
- `ep_rew_mean` stuck at -21 → Agent not learning (check hyperparameters)
- `entropy_loss` drops to 0 quickly → Agent collapsed to single action (increase `ent_coef`)
- `explained_variance` negative → Value function broken (reduce learning rate)
- `approx_kl` very high (>0.1) → Updates too aggressive (reduce `clip_range`)

---

## Tips for Best Results

1. **Start with PPO** - It's the most stable and forgiving
2. **Use at least 500K timesteps** for decent Pong performance
3. **Monitor with TensorBoard** to see if training is progressing
4. **Save videos** to visualize how well your agent is playing
5. **Experiment with hyperparameters** in the `Config.ALGO_PARAMS` dictionary

---

## Pong Scoring
- The game goes to 21 points
- Reward is +1 for scoring, -1 for opponent scoring
- A "good" agent achieves reward > 15 (winning consistently)
- A "perfect" agent achieves reward = 21 (never loses a point)
