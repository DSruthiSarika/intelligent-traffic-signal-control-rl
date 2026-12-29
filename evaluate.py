import os
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from traffic_env import TrafficIntersectionEnv

def episode(policy, seed, rates=(0.55, 0.55, 0.55, 0.55), steps=120):
    env = TrafficIntersectionEnv(episode_steps=steps, arrival_rates=rates)
    obs, _ = env.reset(seed=seed)
    rows, done = [], False
    while not done:
        action = (env.t // 10) % 2 if policy == "Fixed-time" else int(policy.predict(obs, deterministic=True)[0])
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        rows.append({"step": env.t, "queue": info["total_queue"], "reward": reward,
                     "arrivals": info["arrivals"], "phase": info["phase"]})
    return pd.DataFrame(rows)

model_path = "models/ppo_traffic_v2.zip"

if not os.path.exists(model_path):
    raise FileNotFoundError("Train the PPO model first using python train.py.")

ppo = PPO.load(model_path)
os.makedirs("results", exist_ok=True)
summaries, curves = [], []
for name, policy in [("Fixed-time", "Fixed-time"), ("PPO", ppo)]:
    for seed in range(10):
        df = episode(policy, seed + 100)
        df["policy"], df["seed"] = name, seed
        curves.append(df)
        summaries.append({"policy": name, "seed": seed,
                          "mean_queue": df.queue.mean(),
                          "total_reward": df.reward.sum(),
                          "total_arrivals": df.arrivals.sum()})
data, summary = pd.concat(curves, ignore_index=True), pd.DataFrame(summaries)
data.to_csv("results/episode_traces.csv", index=False)
summary.to_csv("results/summary_by_seed.csv", index=False)
print(summary.groupby("policy")[["mean_queue", "total_reward", "total_arrivals"]].agg(["mean", "std"]))
plt.figure(figsize=(9, 5))
for name, group in data.groupby("policy"):
    avg = group.groupby("step").queue.mean()
    plt.plot(avg.index, avg.values, label=name)
plt.xlabel("Simulation step (5 seconds each)")
plt.ylabel("Total queued vehicles")
plt.title("Fixed-time vs PPO")
plt.legend()
plt.tight_layout()
plt.savefig("results/queue_comparison.png", dpi=160)
print("Results saved in results/")
