
import os
import numpy as np
import pandas as pd
from traffic_env import TrafficIntersectionEnv

EPISODES = 1500
ALPHA = 0.15
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995


def discretize(obs):
    queues = np.clip(obs[:4] * 60, 0, 60)

    bins = [
        int(np.digitize(q, [5, 15, 30]))
        for q in queues
    ]

    phase = int(obs[4] >= 0.5)
    switch_timer = int(obs[5] >= 0.5)

    return tuple(bins + [phase, switch_timer])


def train_q_learning():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    env = TrafficIntersectionEnv()

    q_table = np.zeros(
        (4, 4, 4, 4, 2, 2, 2),
        dtype=np.float32
    )

    epsilon = EPSILON_START
    training_results = []

    for episode in range(EPISODES):

        obs, _ = env.reset(seed=episode)
        state = discretize(obs)

        terminated = False
        truncated = False

        episode_reward = 0
        queue_history = []

        while not (terminated or truncated):

            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(q_table[state]))

            next_obs, reward, terminated, truncated, info = env.step(action)

            next_state = discretize(next_obs)

            # Do not bootstrap beyond a terminal state.
            if terminated:
                target = reward
            else:
                target = reward + GAMMA * np.max(q_table[next_state])

            q_table[state + (action,)] += ALPHA * (
                target - q_table[state + (action,)]
            )

            state = next_state

            episode_reward += reward
            queue_history.append(info["total_queue"])

        epsilon = max(
            EPSILON_MIN,
            epsilon * EPSILON_DECAY
        )

        training_results.append({
            "episode": episode + 1,
            "episode_reward": episode_reward,
            "average_queue": np.mean(queue_history),
            "epsilon": epsilon
        })

        if (episode + 1) % 250 == 0:
            print(
                f"Episode {episode + 1}/{EPISODES} "
                f"| Reward={episode_reward:.2f} "
                f"| Average Queue={np.mean(queue_history):.2f} "
                f"| Epsilon={epsilon:.3f}"
            )

    np.save("models/q_table.npy", q_table)

    pd.DataFrame(training_results).to_csv(
        "results/q_learning_training.csv",
        index=False
    )

    print("\nQ-learning training completed!")
    print("Saved: models/q_table.npy")
    print("Saved: results/q_learning_training.csv")

    env.close()

    return q_table


if __name__ == "__main__":
    train_q_learning()
