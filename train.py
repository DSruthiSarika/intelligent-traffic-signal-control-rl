
import os
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

from traffic_env import TrafficIntersectionEnv


def train_ppo(total_timesteps=50000, eval_freq=5000):

    # Create required directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("results/ppo_eval", exist_ok=True)
    os.makedirs("models/best", exist_ok=True)

    # Training environment
    train_env = Monitor(
        TrafficIntersectionEnv()
    )

    # Separate evaluation environment
    eval_env = Monitor(
        TrafficIntersectionEnv()
    )

    # Evaluate PPO periodically and save the best model
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="models/best",
        log_path="results/ppo_eval",
        eval_freq=eval_freq,
        n_eval_episodes=10,
        deterministic=True,
        verbose=1
    )

    # PPO model
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        seed=7,
        verbose=1
    )

    print("\nStarting PPO training...\n")

    # Train the agent
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback
    )

    # Save final model separately from best model
    model.save("models/ppo_traffic_v2")

    print("\nTraining completed!")
    print("Final model: models/ppo_traffic_v2.zip")
    print("Best model: models/best/best_model.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train PPO traffic signal controller"
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=50000
    )

    parser.add_argument(
        "--eval-freq",
        type=int,
        default=5000
    )

    args = parser.parse_args()

    train_ppo(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq
    )
