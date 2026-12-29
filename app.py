
import os
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from traffic_env import TrafficIntersectionEnv


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Adaptive Traffic Signal Control",
    page_icon="🚦",
    layout="wide",
)

st.title("🚦 Intelligent Adaptive Traffic Signal Control")

st.markdown(
    """
    Compare **Fixed-time, PPO and Q-learning** controllers
    using a four-way traffic intersection simulator.
    """
)

MODEL_PATH = "models/ppo_traffic_v2.zip"
Q_TABLE_PATH = "models/q_table.npy"


# --------------------------------------------------
# 2. SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:
    st.header("Simulation Settings")

    duration = st.slider(
        "Simulation steps",
        40, 240, 120, 20
    )

    demand = st.selectbox(
        "Traffic demand",
        [
            "Balanced",
            "North-South rush",
            "East-West rush",
        ],
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=99999,
        value=42,
    )

    run = st.button(
        "Run Simulation",
        type="primary",
        use_container_width=True,
    )


demand_rates = {
    "Balanced": [0.55, 0.55, 0.55, 0.55],
    "North-South rush": [0.9, 0.9, 0.25, 0.25],
    "East-West rush": [0.25, 0.25, 0.9, 0.9],
}


# --------------------------------------------------
# 3. Q-LEARNING STATE
# --------------------------------------------------

def q_state(obs):

    queues = np.clip(obs[:4] * 60, 0, 60)

    bins = [
        int(np.digitize(q, [5, 15, 30]))
        for q in queues
    ]

    phase = int(obs[4] >= 0.5)
    timer = int(obs[5] >= 0.5)

    return tuple(bins + [phase, timer])


# --------------------------------------------------
# 4. SIMULATION FUNCTION
# --------------------------------------------------

def simulate(
    controller,
    rates,
    seed,
    duration,
    q_table=None,
    ppo=None,
):

    env = TrafficIntersectionEnv(
        episode_steps=duration,
        arrival_rates=rates,
    )

    obs, _ = env.reset(seed=int(seed))

    rows = []

    terminated = False
    truncated = False

    while not (terminated or truncated):

        if controller == "Fixed-time":

            action = (env.t // 10) % 2

        elif controller == "PPO":

            action, _ = ppo.predict(
                obs,
                deterministic=True
            )

            action = int(action)

        elif controller == "Q-learning":

            action = int(
                np.argmax(q_table[q_state(obs)])
            )

        else:

            env.close()
            raise ValueError(
                f"Unknown controller: {controller}"
            )

        obs, reward, terminated, truncated, info = env.step(action)

        rows.append({
            "step": env.t,
            "queue": info["total_queue"],
            "phase": info["phase"],
            "reward": float(reward),
            "arrivals": info["arrivals"],
            "vehicles_served": info["vehicles_served"],
            "dropped_arrivals": info["dropped_arrivals"],
            "switched": int(info["switched"]),
            "action_blocked": int(info["action_blocked"]),
            "North": int(info["queue_by_approach"][0]),
            "South": int(info["queue_by_approach"][1]),
            "East": int(info["queue_by_approach"][2]),
            "West": int(info["queue_by_approach"][3]),
        })

    env.close()

    return pd.DataFrame(rows)


# --------------------------------------------------
# 5. RUN ALL CONTROLLERS
# --------------------------------------------------

if run:

    missing = []

    if not os.path.exists(MODEL_PATH):
        missing.append(MODEL_PATH)

    if not os.path.exists(Q_TABLE_PATH):
        missing.append(Q_TABLE_PATH)

    if missing:

        st.error(
            "Missing model file(s): " + ", ".join(missing)
        )

        st.code(
            "python train.py --timesteps 50000\n"
            "python q_learning.py"
        )

    else:

        try:

            with st.spinner("Loading trained models..."):

                ppo_model = PPO.load(MODEL_PATH)
                q_table = np.load(Q_TABLE_PATH)

            rates = demand_rates[demand]

            controllers = [
                "Fixed-time",
                "PPO",
                "Q-learning",
            ]

            results = {}

            progress = st.progress(0)

            for i, name in enumerate(controllers):

                results[name] = simulate(
                    name,
                    rates,
                    seed,
                    duration,
                    q_table=q_table,
                    ppo=ppo_model,
                )

                progress.progress(
                    (i + 1) / len(controllers)
                )

            progress.empty()
            evaluation_path = "results/three_controller_comparison.csv"

           

            # ------------------------------------------
            # 6. PERFORMANCE SUMMARY
            # ------------------------------------------

            summary_rows = []

            for name, data in results.items():

                summary_rows.append({

                    "Controller": name,

                    "Mean queue": data["queue"].mean(),

                    "Total reward": data["reward"].sum(),

                    "Vehicles served": data[
                        "vehicles_served"
                    ].sum(),

                    "Dropped arrivals": data[
                        "dropped_arrivals"
                    ].sum(),

                    "Signal switches": data[
                        "switched"
                    ].sum(),

                    "Blocked actions": data[
                        "action_blocked"
                    ].sum(),

                })

            summary = pd.DataFrame(summary_rows)

            st.success("Simulation completed successfully!")

            st.subheader(f"Results — {demand}")

            # ------------------------------------------
            # 7. KEY PERFORMANCE INDICATORS
            # ------------------------------------------

            fixed_queue = summary.loc[
                summary["Controller"] == "Fixed-time",
                "Mean queue"
            ].iloc[0]

            ppo_queue = summary.loc[
                summary["Controller"] == "PPO",
                "Mean queue"
            ].iloc[0]

            q_queue = summary.loc[
                summary["Controller"] == "Q-learning",
                "Mean queue"
            ].iloc[0]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Fixed-time mean queue",
                f"{fixed_queue:.2f}"
            )

            c2.metric(
                "PPO mean queue",
                f"{ppo_queue:.2f}",
                delta=f"{ppo_queue - fixed_queue:.2f}",
                delta_color="inverse",
            )

            c3.metric(
                "Q-learning mean queue",
                f"{q_queue:.2f}",
                delta=f"{q_queue - fixed_queue:.2f}",
                delta_color="inverse",
            )

            m1, m2 = st.columns(2)

            m1.metric(
                "PPO queue reduction",
                f"{100 * (fixed_queue - ppo_queue) / max(fixed_queue, 1e-9):.1f}%"
            )

            m2.metric(
                "Q-learning queue reduction",
                f"{100 * (fixed_queue - q_queue) / max(fixed_queue, 1e-9):.1f}%"
            )

            # ------------------------------------------
            # 8. CONTROLLER METRICS
            # ------------------------------------------

            st.subheader("Controller Performance")

            st.dataframe(
                summary.round(3),
                use_container_width=True,
                hide_index=True,
            )

            # ------------------------------------------
            # 9. VISUALIZATION TABS
            # ------------------------------------------

            tab1, tab2, tab3, tab4 = st.tabs([
                "Queue Comparison",
                "Traffic by Direction",
                "Throughput",
                "Signal Behaviour",
            ])

            # TAB 1: Queue comparison
            
            
            with tab1:

                st.markdown("#### Total queue over time")

                fig, ax = plt.subplots(figsize=(10, 4))

                # Fixed-time controller
                ax.plot(
                    results["Fixed-time"]["step"],
                    results["Fixed-time"]["queue"],
                    label="Fixed-time",
                    linewidth=2,
                )

                # PPO controller
                ax.plot(
                    results["PPO"]["step"],
                    results["PPO"]["queue"],
                    label="PPO",
                    linewidth=2,
                    linestyle="--",
                )

                # Q-learning controller
                ax.plot(
                    results["Q-learning"]["step"],
                    results["Q-learning"]["queue"],
                    label="Q-learning",
                    linewidth=2,
                    linestyle=":",
                    marker="o",
                    markersize=3,
                )

                ax.set_xlabel("Simulation step")
                ax.set_ylabel("Queued vehicles")
                ax.set_title("Traffic Queue Comparison")

                ax.legend()
                ax.grid(alpha=0.25)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            
            # TAB 2: Queue by direction

            with tab2:

                st.markdown("#### Queue length by direction")

                selected_controller = st.selectbox(
                    "Select controller",
                    controllers,
                    key="direction_controller",
                )

                direction_data = results[
                    selected_controller
                ]

                fig, ax = plt.subplots(figsize=(10, 4))

                for direction in [
                    "North",
                    "South",
                    "East",
                    "West",
                ]:

                    ax.plot(
                        direction_data["step"],
                        direction_data[direction],
                        label=direction,
                    )

                ax.set_xlabel("Simulation step")
                ax.set_ylabel("Queued vehicles")
                ax.set_title(
                    f"Queue by Direction — {selected_controller}"
                )
                ax.legend()
                ax.grid(alpha=0.25)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            # TAB 3: Throughput

            with tab3:

                st.markdown("#### Vehicles served")

                fig, ax = plt.subplots(figsize=(8, 4))

                ax.bar(
                    summary["Controller"],
                    summary["Vehicles served"],
                )

                ax.set_ylabel("Vehicles served")
                ax.set_title("Controller Throughput")

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            # TAB 4: Signal behaviour

            with tab4:

                st.markdown("#### Signal switching")

                fig, ax = plt.subplots(figsize=(8, 4))

                ax.bar(
                    summary["Controller"],
                    summary["Signal switches"],
                )

                ax.set_ylabel("Number of switches")
                ax.set_title("Signal Switching Comparison")

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                st.markdown("#### Blocked actions")

                fig, ax = plt.subplots(figsize=(8, 4))

                ax.bar(
                    summary["Controller"],
                    summary["Blocked actions"],
                )

                ax.set_ylabel("Blocked actions")
                ax.set_title("Minimum Green-Time Constraint")

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                
            
            # ------------------------------------------
            # 10. DOWNLOAD RESULTS
            # ------------------------------------------

            st.subheader("Download Results")

            st.download_button(
                "Download Comparison CSV",
                data=summary.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="traffic_controller_comparison.csv",
                mime="text/csv",
            )

            st.caption(
                "Educational traffic simulation. Each step represents "
                "5 simulated seconds. Results depend on traffic demand "
                "and random seed and are not real-world traffic predictions."
            )

        except Exception as exc:

            st.error(
                f"Could not run the comparison: {exc}"
            )


else:

    st.info(
        "Choose a traffic demand scenario in the sidebar "
        "and click Run Simulation to compare all three controllers."
    )

    st.markdown(
        """
        ### Available controllers

        - **Fixed-time:** Uses a predefined signal switching schedule.
        - **PPO:** Uses a trained Proximal Policy Optimization agent.
        - **Q-learning:** Uses a learned Q-table to select signal phases.
        """
    )
