
import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

# --------------------------------------------------
# 1. Load controller comparison results
# --------------------------------------------------

path = "results/three_controller_comparison.csv"

if not os.path.exists(path):
    raise FileNotFoundError(
        "Run python compare_all.py first."
    )

df = pd.read_csv(path)

summary = df.groupby("controller").agg(
    mean_queue=("mean_queue", "mean"),
    std_queue=("mean_queue", "std"),
    mean_reward=("total_reward", "mean"),
    mean_served=("vehicles_served", "mean"),
    mean_switches=("switches", "mean"),
    mean_blocked=("blocked_actions", "mean"),
)

print("\nFinal controller comparison:\n")
print(summary.round(3))


# --------------------------------------------------
# 2. Mean queue comparison
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    summary.index,
    summary["mean_queue"],
    yerr=summary["std_queue"],
    capsize=5
)

plt.ylabel("Mean queue (vehicles)")
plt.title("Traffic Signal Controller Comparison")
plt.tight_layout()

plt.savefig(
    "results/mean_queue_comparison.png",
    dpi=200
)

plt.close()


# --------------------------------------------------
# 3. Reward comparison
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    summary.index,
    summary["mean_reward"]
)

plt.ylabel("Mean episode reward")
plt.title("Reward Comparison")
plt.tight_layout()

plt.savefig(
    "results/reward_comparison.png",
    dpi=200
)

plt.close()


# --------------------------------------------------
# 4. Vehicles served comparison
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    summary.index,
    summary["mean_served"]
)

plt.ylabel("Vehicles served per episode")
plt.title("Throughput Comparison")
plt.tight_layout()

plt.savefig(
    "results/throughput_comparison.png",
    dpi=200
)

plt.close()


# --------------------------------------------------
# 5. Signal switching comparison
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    summary.index,
    summary["mean_switches"]
)

plt.ylabel("Average signal switches")
plt.title("Signal Switching Comparison")
plt.tight_layout()

plt.savefig(
    "results/switching_comparison.png",
    dpi=200
)

plt.close()


# --------------------------------------------------
# 6. Blocked actions comparison
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    summary.index,
    summary["mean_blocked"]
)

plt.ylabel("Average blocked actions")
plt.title("Minimum Green-Time Constraint")
plt.tight_layout()

plt.savefig(
    "results/blocked_actions_comparison.png",
    dpi=200
)

plt.close()


# --------------------------------------------------
# 7. Q-learning training progress
# --------------------------------------------------

q_path = "results/q_learning_training.csv"

if os.path.exists(q_path):

    q_df = pd.read_csv(q_path)

    plt.figure(figsize=(9, 5))

    plt.plot(
        q_df["episode"],
        q_df["average_queue"]
    )

    plt.xlabel("Episode")
    plt.ylabel("Average queue")
    plt.title("Q-learning Training Progress")
    plt.tight_layout()

    plt.savefig(
        "results/q_learning_training.png",
        dpi=200
    )

    plt.close()


# --------------------------------------------------
# 8. PPO training progress
# --------------------------------------------------

ppo_path = "results/ppo_eval/evaluations.npz"

if os.path.exists(ppo_path):

    import numpy as np

    data = np.load(ppo_path)

    timesteps = data["timesteps"]
    rewards = data["results"].mean(axis=1)

    plt.figure(figsize=(9, 5))

    plt.plot(
        timesteps,
        rewards
    )

    plt.xlabel("Training timesteps")
    plt.ylabel("Mean evaluation reward")
    plt.title("PPO Training Progress")
    plt.tight_layout()

    plt.savefig(
        "results/ppo_training.png",
        dpi=200
    )

    plt.close()


print("\nGraphs saved in results/:")
print("1. mean_queue_comparison.png")
print("2. reward_comparison.png")
print("3. throughput_comparison.png")
print("4. switching_comparison.png")
print("5. blocked_actions_comparison.png")
print("6. q_learning_training.png (if available)")
print("7. ppo_training.png (if available)")
