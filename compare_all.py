
import os
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from traffic_env import TrafficIntersectionEnv

EPISODES = 100
STEPS = 120

SCENARIOS = {
    "Balanced": [0.55, 0.55, 0.55, 0.55],
    "North-South Rush": [0.90, 0.90, 0.30, 0.30],
    "East-West Rush": [0.30, 0.30, 0.90, 0.90],
}


def q_state(obs):
    queues = np.clip(obs[:4] * 60, 0, 60)
    bins = [
        int(np.digitize(q, [5, 15, 30]))
        for q in queues
    ]
    phase = int(obs[4] >= 0.5)
    timer = int(obs[5] >= 0.5)
    return tuple(bins + [phase, timer])


def fixed_action(obs, t):
    return (t // 10) % 2


def run_episode(env, controller, seed, q_table=None, ppo=None):
    obs, _ = env.reset(seed=seed)

    total_queue = 0
    total_reward = 0.0
    total_arrivals = 0
    total_served = 0
    total_dropped = 0
    total_switches = 0
    total_blocked = 0

    for t in range(STEPS):
        if controller == "Fixed-time":
            action = fixed_action(obs, t)

        elif controller == "Q-learning":
            action = int(np.argmax(q_table[q_state(obs)]))

        elif controller == "PPO":
            action, _ = ppo.predict(obs, deterministic=True)
            action = int(action)

        else:
            raise ValueError(f"Unknown controller: {controller}")

        obs, reward, terminated, truncated, info = env.step(action)

        total_queue += info["total_queue"]
        total_reward += float(reward)
        total_arrivals += info["arrivals"]
        total_served += info["vehicles_served"]
        total_dropped += info["dropped_arrivals"]
        total_switches += int(info["switched"])
        total_blocked += int(info["action_blocked"])

        if terminated or truncated:
            break

    actual_steps = t + 1

    return {
        "controller": controller,
        "scenario": env.scenario_name,
        "seed": seed,
        "mean_queue": total_queue / actual_steps,
        "total_reward": total_reward,
        "arrivals": total_arrivals,
        "vehicles_served": total_served,
        "dropped_arrivals": total_dropped,
        "switches": total_switches,
        "blocked_actions": total_blocked,
    }



def main():
    os.makedirs("results", exist_ok=True)

    q_path = "models/q_table.npy"
    ppo_path = "models/ppo_traffic_v2.zip"

    if not os.path.exists(q_path):
        raise FileNotFoundError(f"Missing {q_path}")

    if not os.path.exists(ppo_path):
        raise FileNotFoundError(f"Missing {ppo_path}")

    q_table = np.load(q_path)
    ppo = PPO.load(ppo_path)

    rows = []
    controllers = ["Fixed-time", "Q-learning", "PPO"]

    for scenario, rates in SCENARIOS.items():
        print(f"\nEvaluating scenario: {scenario}")

        for seed in range(EPISODES):
            print(f"Episode {seed + 1}/{EPISODES}")

            for controller in controllers:
                env = TrafficIntersectionEnv(
                    episode_steps=STEPS,
                    arrival_rates=rates
                )
                env.scenario_name = scenario

                result = run_episode(
                    env,
                    controller,
                    seed,
                    q_table=q_table,
                    ppo=ppo
                )

                rows.append(result)
                env.close()

    df = pd.DataFrame(rows)

    detailed_path = "results/multi_scenario_comparison.csv"
    summary_path = "results/multi_scenario_summary.csv"

    df.to_csv(detailed_path, index=False)

    summary = df.groupby(
        ["scenario", "controller"]
    ).agg(
        mean_queue=("mean_queue", "mean"),
        std_queue=("mean_queue", "std"),
        mean_reward=("total_reward", "mean"),
        mean_arrivals=("arrivals", "mean"),
        mean_vehicles_served=("vehicles_served", "mean"),
        mean_dropped_arrivals=("dropped_arrivals", "mean"),
        mean_switches=("switches", "mean"),
        mean_blocked_actions=("blocked_actions", "mean"),
    ).round(3)

    summary.to_csv(summary_path)

    print("\nFINAL MULTI-SCENARIO RESULTS")
    print("=" * 70)
    print(summary.to_string())

    

    print(f"\nSaved: {detailed_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
