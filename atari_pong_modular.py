"""
Modular Atari Pong RL Training and Testing Framework

This module provides a flexible framework to train and test different
reinforcement learning algorithms (PPO, DQN, A2C) on the Atari Pong game.

Key Features:
- Modular algorithm selection (PPO, DQN, A2C)
- Video recording of test episodes
- Configurable training parameters
- Model saving and loading
- Performance evaluation

Usage:
    python atari_pong_modular.py --algorithm PPO --train --timesteps 100000
    python atari_pong_modular.py --algorithm PPO --test --record
"""

import os
import argparse
from datetime import datetime
from typing import Optional, Tuple, Type

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo

# Stable Baselines3 imports
from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.logger import configure

# Register Atari environments
import ale_py
gym.register_envs(ale_py)


# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """
    Configuration class holding all hyperparameters and settings.

    Modify these values to experiment with different configurations.
    """
    # Environment settings
    #ENV_ID = "ALE/Pong-v5" -- doesn't work
    ENV_ID = "PongNoFrameskip-v4"

    FRAME_SKIP = 4          # Number of frames to skip (action repeat)
    FRAME_STACK = 4         # Number of frames to stack for temporal info

    # Training settings
    # NOTE: Pong requires ~500K-1M timesteps to start winning consistently
    # With 1M timesteps, PPO typically achieves reward > 15 (wins most games)
    DEFAULT_TIMESTEPS = 1_000_000
    EVAL_FREQ = 25_000      # Evaluate every N timesteps
    EVAL_EPISODES = 5       # Number of episodes for evaluation
    CHECKPOINT_FREQ = 50_000  # Save checkpoint every N timesteps

    # Directory settings
    MODEL_DIR = "models"
    LOG_DIR = "logs"
    VIDEO_DIR = "videos"

    # Algorithm-specific hyperparameters
    # These are tuned for Atari games based on published research
    ALGO_PARAMS = {
        "PPO": {
            # Optimized PPO settings for Atari (based on SB3 rl-zoo)
            "learning_rate": 2.5e-4,
            "n_steps": 128,           # Steps per environment per update
            "batch_size": 256,        # Minibatch size
            "n_epochs": 4,            # Number of epochs per update
            "gamma": 0.99,            # Discount factor
            "gae_lambda": 0.95,       # GAE lambda
            "clip_range": 0.1,        # PPO clipping parameter
            "ent_coef": 0.01,         # Entropy coefficient for exploration
            "vf_coef": 0.5,           # Value function coefficient
            "max_grad_norm": 0.5,     # Gradient clipping
            "verbose": 1,
        },
        "DQN": {
            # DQN settings - requires more timesteps than PPO
            "learning_rate": 1e-4,
            "buffer_size": 100_000,
            "learning_starts": 50_000,  # Start learning after 50k steps
            "batch_size": 32,
            "gamma": 0.99,
            "target_update_interval": 10_000,
            "train_freq": 4,
            "gradient_steps": 1,
            "exploration_fraction": 0.1,
            "exploration_final_eps": 0.01,
            "verbose": 1,
        },
        "A2C": {
            # A2C settings for Atari
            "learning_rate": 7e-4,
            "n_steps": 5,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "ent_coef": 0.01,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "verbose": 1,
        },
    }


# =============================================================================
# CUSTOM CALLBACKS FOR ENHANCED LOGGING
# =============================================================================

class TensorBoardCallback(BaseCallback):
    """
    Custom callback for logging additional metrics to TensorBoard.

    This callback logs:
    - Episode rewards and lengths
    - Win/loss tracking (Pong-specific)
    - Rolling averages
    - Hyperparameters

    Metrics are logged under custom/ prefix in TensorBoard.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.wins = 0
        self.losses = 0
        self.total_games = 0

    def _on_training_start(self) -> None:
        """Log hyperparameters at the start of training."""
        # Log hyperparameters to TensorBoard
        hparam_dict = {
            "algorithm": self.model.__class__.__name__,
            "learning_rate": self.model.learning_rate,
            "gamma": self.model.gamma,
            "n_envs": self.model.n_envs,
        }

        # Add algorithm-specific params
        if hasattr(self.model, 'n_steps'):
            hparam_dict["n_steps"] = self.model.n_steps
        if hasattr(self.model, 'batch_size'):
            hparam_dict["batch_size"] = self.model.batch_size
        if hasattr(self.model, 'ent_coef'):
            hparam_dict["ent_coef"] = self.model.ent_coef

        # Log as text
        self.logger.record("hparams/algorithm", self.model.__class__.__name__)
        self.logger.record("hparams/learning_rate", self.model.learning_rate)

    def _on_step(self) -> bool:
        """Called at every step. Log episode info when episodes complete."""
        # Check for completed episodes in any of the parallel environments
        for idx, done in enumerate(self.locals.get('dones', [])):
            if done:
                # Get info from the environment
                infos = self.locals.get('infos', [])
                if idx < len(infos):
                    info = infos[idx]

                    # Get episode statistics if available
                    if 'episode' in info:
                        ep_reward = info['episode']['r']
                        ep_length = info['episode']['l']

                        self.episode_rewards.append(ep_reward)
                        self.episode_lengths.append(ep_length)

                        # Pong-specific: track wins/losses
                        # In Pong, reward > 0 means we won more points than opponent
                        if ep_reward > 0:
                            self.wins += 1
                        else:
                            self.losses += 1
                        self.total_games += 1

                        # Log individual episode metrics
                        self.logger.record("episode/reward", ep_reward)
                        self.logger.record("episode/length", ep_length)

                        # Log rolling averages (last 100 episodes)
                        if len(self.episode_rewards) >= 10:
                            last_100 = self.episode_rewards[-100:]
                            self.logger.record("episode/reward_mean_100", np.mean(last_100))
                            self.logger.record("episode/reward_std_100", np.std(last_100))
                            self.logger.record("episode/reward_min_100", np.min(last_100))
                            self.logger.record("episode/reward_max_100", np.max(last_100))

                        # Log win rate
                        if self.total_games > 0:
                            win_rate = self.wins / self.total_games
                            self.logger.record("pong/win_rate", win_rate)
                            self.logger.record("pong/total_wins", self.wins)
                            self.logger.record("pong/total_losses", self.losses)

        return True

    def _on_rollout_end(self) -> None:
        """Called at the end of a rollout. Log training metrics."""
        # Log current timestep progress
        progress = self.num_timesteps / self.locals.get('total_timesteps', 1)
        self.logger.record("progress/completion_pct", progress * 100)
        self.logger.record("progress/timesteps", self.num_timesteps)

        # Log policy metrics if available (PPO/A2C specific)
        if hasattr(self.model, 'policy'):
            # Log learning rate (may be scheduled)
            if callable(self.model.learning_rate):
                current_lr = self.model.learning_rate(progress)
            else:
                current_lr = self.model.learning_rate
            self.logger.record("train/current_learning_rate", current_lr)


# =============================================================================
# ENVIRONMENT CREATION
# =============================================================================

def make_atari_env(env_id: str = Config.ENV_ID, render_mode: Optional[str] = None) -> gym.Env:
    """
    Create a single Atari environment with standard preprocessing.

    The preprocessing includes:
    1. NoopReset: Random number of no-ops at the start
    2. MaxAndSkip: Take max over last 2 frames, skip frames
    3. Resize: Resize to 84x84
    4. Grayscale: Convert to grayscale

    Args:
        env_id: The Gymnasium environment ID
        render_mode: Render mode ('human', 'rgb_array', or None)

    Returns:
        Preprocessed Gymnasium environment
    """
    env = gym.make(env_id, render_mode=render_mode)
    # AtariWrapper applies standard Atari preprocessing
    env = AtariWrapper(env, frame_skip=Config.FRAME_SKIP)
    return env


def make_vec_env(env_id: str = Config.ENV_ID, n_envs: int = 1) -> DummyVecEnv:
    """
    Create a vectorized environment with frame stacking.

    Vectorized environments allow for parallel execution and are required
    by Stable Baselines3. Frame stacking provides temporal information
    to the agent (e.g., ball direction in Pong).

    Args:
        env_id: The Gymnasium environment ID
        n_envs: Number of parallel environments

    Returns:
        Vectorized and frame-stacked environment
    """
    def _make_env():
        return make_atari_env(env_id)

    # Create vectorized environment
    vec_env = DummyVecEnv([_make_env for _ in range(n_envs)])

    # Stack frames for temporal information
    vec_env = VecFrameStack(vec_env, n_stack=Config.FRAME_STACK)

    # Transpose image for PyTorch (channels first)
    vec_env = VecTransposeImage(vec_env)

    return vec_env


# =============================================================================
# ALGORITHM FACTORY
# =============================================================================

def get_algorithm_class(algo_name: str) -> Type[BaseAlgorithm]:
    """
    Get the algorithm class based on the algorithm name.

    This factory function allows easy switching between algorithms.

    Args:
        algo_name: Name of the algorithm ('PPO', 'DQN', 'A2C')

    Returns:
        The corresponding Stable Baselines3 algorithm class

    Raises:
        ValueError: If the algorithm is not supported
    """
    algorithms = {
        "PPO": PPO,
        "DQN": DQN,
        "A2C": A2C,
    }

    if algo_name not in algorithms:
        raise ValueError(f"Unknown algorithm: {algo_name}. Choose from {list(algorithms.keys())}")

    return algorithms[algo_name]


def get_policy_type(algo_name: str) -> str:
    """
    Get the appropriate policy type for each algorithm.

    - CnnPolicy: For image-based observations (Atari)
    - MlpPolicy: For vector observations

    Args:
        algo_name: Name of the algorithm

    Returns:
        Policy type string
    """
    # All algorithms use CnnPolicy for Atari (image observations)
    return "CnnPolicy"


# =============================================================================
# TRAINING
# =============================================================================

def train(
    algo_name: str,
    total_timesteps: int = Config.DEFAULT_TIMESTEPS,
    n_envs: int = 8,
    save_path: Optional[str] = None,
) -> BaseAlgorithm:
    """
    Train an RL agent on Atari Pong.

    This function:
    1. Creates the training environment
    2. Initializes the chosen algorithm
    3. Sets up callbacks for evaluation and checkpointing
    4. Trains the agent
    5. Saves the final model

    Args:
        algo_name: Name of the algorithm to use
        total_timesteps: Total number of training timesteps
        n_envs: Number of parallel environments
        save_path: Path to save the model (optional)

    Returns:
        Trained model
    """
    print(f"\n{'='*60}")
    print(f"Training {algo_name} on {Config.ENV_ID}")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Parallel environments: {n_envs}")
    print(f"{'='*60}\n")

    # Create directories
    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    os.makedirs(Config.LOG_DIR, exist_ok=True)

    # Create training environment
    train_env = make_vec_env(Config.ENV_ID, n_envs=n_envs)

    # Create evaluation environment
    eval_env = make_vec_env(Config.ENV_ID, n_envs=1)

    # Get algorithm class and parameters
    AlgoClass = get_algorithm_class(algo_name)
    policy = get_policy_type(algo_name)
    params = Config.ALGO_PARAMS.get(algo_name, {})

    # Create the model
    model = AlgoClass(
        policy=policy,
        env=train_env,
        tensorboard_log=Config.LOG_DIR,
        **params
    )

    # Setup callbacks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Evaluation callback - evaluates and saves best model
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{Config.MODEL_DIR}/{algo_name}_best",
        log_path=Config.LOG_DIR,
        eval_freq=Config.EVAL_FREQ // n_envs,  # Adjust for parallel envs
        n_eval_episodes=Config.EVAL_EPISODES,
        deterministic=True,
    )

    # Checkpoint callback - saves periodic checkpoints
    checkpoint_callback = CheckpointCallback(
        save_freq=Config.CHECKPOINT_FREQ // n_envs,
        save_path=f"{Config.MODEL_DIR}/checkpoints",
        name_prefix=f"{algo_name}_{timestamp}",
    )

    # Custom TensorBoard callback for detailed logging
    tensorboard_callback = TensorBoardCallback(verbose=1)

    # Train the model
    print("Starting training...")
    print(f"TensorBoard logs: {Config.LOG_DIR}")
    print("Run 'tensorboard --logdir logs' to view training progress\n")

    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback, tensorboard_callback],
        progress_bar=True,
    )

    # Save the final model
    if save_path is None:
        save_path = f"{Config.MODEL_DIR}/{algo_name}_pong_{timestamp}"

    model.save(save_path)
    print(f"\nModel saved to: {save_path}")

    # Cleanup
    train_env.close()
    eval_env.close()

    return model


# =============================================================================
# TESTING & EVALUATION
# =============================================================================

def make_test_env(env_id: str, render_mode: Optional[str] = None, video_folder: Optional[str] = None) -> gym.Env:
    """
    Create a test environment with optional video recording.

    Args:
        env_id: The Gymnasium environment ID
        render_mode: Render mode ('human', 'rgb_array', or None)
        video_folder: If provided, record videos to this folder

    Returns:
        Gymnasium environment
    """
    env = gym.make(env_id, render_mode=render_mode)
    env = AtariWrapper(env, frame_skip=Config.FRAME_SKIP)

    if video_folder:
        env = RecordVideo(
            env,
            video_folder=video_folder,
            episode_trigger=lambda x: True,  # Record all episodes
            name_prefix="pong"
        )

    return env


def make_test_vec_env(env_id: str, render_mode: Optional[str] = None, video_folder: Optional[str] = None):
    """
    Create a vectorized test environment with frame stacking and optional video recording.
    """
    def _make_env():
        return make_test_env(env_id, render_mode=render_mode, video_folder=video_folder)

    vec_env = DummyVecEnv([_make_env])
    vec_env = VecFrameStack(vec_env, n_stack=Config.FRAME_STACK)
    vec_env = VecTransposeImage(vec_env)

    return vec_env


def test(
    algo_name: str,
    model_path: Optional[str] = None,
    n_episodes: int = 5,
    record_video: bool = False,
    render: bool = True,
) -> Tuple[float, float]:
    """
    Test a trained RL agent on Atari Pong.

    This function:
    1. Loads a trained model
    2. Runs test episodes
    3. Optionally records video
    4. Reports performance statistics

    Args:
        algo_name: Name of the algorithm
        model_path: Path to the saved model (uses best model if None)
        n_episodes: Number of test episodes
        record_video: Whether to record a video
        render: Whether to render the game in real-time

    Returns:
        Tuple of (mean_reward, std_reward)
    """
    print(f"\n{'='*60}")
    print(f"Testing {algo_name} on {Config.ENV_ID}")
    print(f"Episodes: {n_episodes}")
    print(f"Record video: {record_video}")
    print(f"{'='*60}\n")

    # Determine model path
    if model_path is None:
        model_path = f"{Config.MODEL_DIR}/{algo_name}_best/best_model"

    # Load the model
    AlgoClass = get_algorithm_class(algo_name)
    model = AlgoClass.load(model_path)
    print(f"Loaded model from: {model_path}")

    # Use a unique log directory for test runs
    test_log_dir = os.path.join(Config.LOG_DIR, f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(test_log_dir, exist_ok=True)
    test_logger = configure(folder=test_log_dir, format_strings=["stdout", "tensorboard"])
    model.set_logger(test_logger)

    # Setup video folder if recording
    video_folder = None
    if record_video:
        os.makedirs(Config.VIDEO_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_folder = f"{Config.VIDEO_DIR}/{algo_name}_{timestamp}"
        print(f"Videos will be saved to: {video_folder}")

    # Create test environment with proper frame stacking
    render_mode = "rgb_array" if record_video else ("human" if render else None)
    env = make_test_vec_env(Config.ENV_ID, render_mode=render_mode, video_folder=video_folder)

    # Run test episodes
    episode_rewards = []
    episode_lengths = []

    for episode in range(n_episodes):
        obs = env.reset()
        done = False
        episode_reward = 0
        episode_length = 0

        while not done:
            # Get action from model - obs is already properly shaped from vec env
            action, _ = model.predict(obs, deterministic=True)

            # Take step in environment
            obs, reward, dones, infos = env.step(action)
            done = dones[0]

            episode_reward += reward[0]
            episode_length += 1

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        print(f"Episode {episode + 1}: Reward = {episode_reward:.1f}, Length = {episode_length}")

        model.logger.record("test/episode_reward", episode_reward)
        # Use a unique step for TensorBoard logging: prefer model.num_timesteps, else use timestamp
        #step = getattr(model, 'num_timesteps', 0)
        #if not step or step == 0:
        #    step = int(datetime.now().timestamp())
        model.logger.dump(step=episode + 1)

    env.close()

    # Calculate statistics
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)

    print(f"\n{'='*60}")
    print(f"Results over {n_episodes} episodes:")
    print(f"  Mean Reward: {mean_reward:.2f} (+/- {std_reward:.2f})")
    print(f"  Mean Episode Length: {mean_length:.1f}")
    print(f"{'='*60}\n")

    if record_video and video_folder:
        print(f"Videos saved to: {video_folder}")

    model.logger.record("test/mean_reward", mean_reward)
    model.logger.record("test/std_reward", std_reward)
    model.logger.record("test/mean_length", mean_length)
    model.logger.dump(step=n_episodes)

    return mean_reward, std_reward


def evaluate_model(
    algo_name: str,
    model_path: Optional[str] = None,
    n_episodes: int = 10,
) -> Tuple[float, float]:
    """
    Quick evaluation of a model using Stable Baselines3's evaluate_policy.

    This is faster than the full test() function as it doesn't render
    or record video.

    Args:
        algo_name: Name of the algorithm
        model_path: Path to the saved model
        n_episodes: Number of evaluation episodes

    Returns:
        Tuple of (mean_reward, std_reward)
    """
    if model_path is None:
        model_path = f"{Config.MODEL_DIR}/{algo_name}_best/best_model"

    AlgoClass = get_algorithm_class(algo_name)
    model = AlgoClass.load(model_path)

    eval_env = make_vec_env(Config.ENV_ID, n_envs=1)

    mean_reward, std_reward = evaluate_policy(
        model, eval_env, n_eval_episodes=n_episodes, deterministic=True
    )

    eval_env.close()

    print(f"Evaluation ({n_episodes} episodes): {mean_reward:.2f} +/- {std_reward:.2f}")
    return mean_reward, std_reward


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and test RL algorithms on Atari Pong",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train PPO for 100k steps:
    python atari_pong_modular.py --algorithm PPO --train --timesteps 100000
  
  Train DQN for 500k steps:
    python atari_pong_modular.py --algorithm DQN --train --timesteps 500000
  
  Test trained PPO model with video recording:
    python atari_pong_modular.py --algorithm PPO --test --record
  
  Test specific model file:
    python atari_pong_modular.py --algorithm PPO --test --model models/PPO_best/best_model
        """
    )

    parser.add_argument(
        "--algorithm", "-a",
        type=str,
        choices=["PPO", "DQN", "A2C"],
        default="PPO",
        help="RL algorithm to use (default: PPO)"
    )

    parser.add_argument(
        "--train",
        action="store_true",
        help="Train the model"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Test the model"
    )

    parser.add_argument(
        "--timesteps", "-t",
        type=int,
        default=Config.DEFAULT_TIMESTEPS,
        help=f"Number of training timesteps (default: {Config.DEFAULT_TIMESTEPS})"
    )

    parser.add_argument(
        "--episodes", "-e",
        type=int,
        default=5,
        help="Number of test episodes (default: 5)"
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Path to model file for testing"
    )

    parser.add_argument(
        "--record", "-r",
        action="store_true",
        help="Record video during testing"
    )

    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Don't render during testing"
    )

    parser.add_argument(
        "--n-envs",
        type=int,
        default=8,
        help="Number of parallel environments for training (default: 8)"
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    print("\n" + "="*60)
    print("  ATARI PONG RL TRAINING FRAMEWORK")
    print("="*60)
    print(f"  Algorithm: {args.algorithm}")
    print(f"  Environment: {Config.ENV_ID}")
    print("="*60 + "\n")

    if args.train:
        train(
            algo_name=args.algorithm,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
        )

    if args.test:
        test(
            algo_name=args.algorithm,
            model_path=args.model,
            n_episodes=args.episodes,
            record_video=args.record,
            render=not args.no_render,
        )

    if not args.train and not args.test:
        print("Please specify --train and/or --test")
        print("Use --help for more information")


if __name__ == "__main__":
    main()

