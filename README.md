# Intelligent Traffic Signal Control Using Reinforcement Learning

An intelligent traffic signal control system that uses **Reinforcement Learning (RL)** to manage traffic at a four-way intersection. The project implements and compares **PPO, Q-learning, and Fixed-time control** using a custom Gymnasium environment.

A Pygame-based visualization demonstrates the traffic intersection and allows users to switch between the three controllers.

## Features

- Custom four-way traffic intersection environment using Gymnasium.
- PPO implementation using Stable-Baselines3.
- Tabular Q-learning implementation.
- Fixed-time traffic signal baseline.
- Comparison using identical random seeds.
- Evaluation under balanced and asymmetric traffic conditions.
- Interactive Pygame visualization.
- Streamlit dashboard for performance analysis.
- Performance metrics including average queue length, reward, and vehicles served.

## Technologies Used

- Python
- NumPy and Pandas
- Gymnasium
- Stable-Baselines3
- PyTorch
- Pygame
- Streamlit
- Matplotlib

## Project Structure

```text
traffic_rl_ppo_project/
│
├── traffic_env.py
├── train.py
├── q_learning.py
├── compare_all.py
├── evaluate.py
├── plot_results.py
├── app.py
│
├── models/
│   ├── ppo_traffic_v2.zip
│   └── q_table.npy
│
├── results/
│   ├── three_controller_comparison.csv
│   ├── three_controller_summary.csv
│   ├── multi_scenario_comparison.csv
│   ├── multi_scenario_summary.csv
│   └── performance graphs
│
├── requirements.txt
└── README.md
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

**2. Create a virtual environment**

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

**3. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

## Running the Project

**1. Train PPO**

```bash
python train.py
```

**2. Train Q-learning**

```bash
python q_learning.py
```

**3. Evaluate the controllers**

```bash
python compare_all.py
```

**4. Generate performance graphs**

```bash
python plot_results.py
```

**5. Launch the Streamlit dashboard**

```bash
python -m streamlit run app.py
```

**6. Launch the Pygame visualization**

```bash
python visual_simulation.py
```

Use the following keyboard controls:

| Key | Controller |
|---|---|
| 1 | Fixed-time |
| 2 | PPO |
| 3 | Q-learning |
| R | Reset simulation |
| ESC | Exit |

## Environment Design

The custom environment models a four-way intersection with four traffic queues.

**State space**

The observation consists of six values:

- Four normalized queue lengths.
- Current traffic signal phase.
- Time elapsed since the last signal switch.

**Action space**

Two possible actions:

- Action 0: North-South green.
- Action 1: East-West green.

**Reward function**

The reward penalizes the total traffic queue and unnecessary signal switching:

\[
R_t=-Q_t-0.5S_t
\]

Where:

- \(Q_t\) is the total queue length.
- \(S_t=1\) when the signal switches, otherwise 0.

Each simulation step represents five simulated seconds.

## Experimental Results

The controllers were evaluated over 100 episodes using the same random seeds.

### Balanced Traffic

| Controller | Average Queue |
|---|---:|
| Fixed-time | 8.544 |
| PPO | 3.340 |
| Q-learning | 3.326 |

### Asymmetric Traffic Scenarios

| Traffic Scenario | Fixed-time | PPO | Q-learning |
|---|---:|---:|---:|
| Balanced | 8.544 | 3.340 | 3.326 |
| North-South Rush | 12.945 | 7.761 | 6.617 |
| East-West Rush | 14.317 | 8.021 | 5.975 |

**Key observations**

- Both reinforcement learning approaches reduced average queue length compared with fixed-time control.
- Q-learning achieved slightly lower average queues than PPO in the balanced scenario.
- Q-learning showed a larger advantage under the two asymmetric traffic scenarios.
- The results indicate that adaptive signal decisions can improve performance in this simulated environment.

Note: The trained models were evaluated under different traffic demands without retraining separately for each scenario.

## Limitations

- The environment is a simplified four-way intersection simulator.
- Traffic arrivals are generated using Poisson distributions.
- Vehicle movements, turning behavior, pedestrians, and real-world road conditions are not fully modeled.
- The simulation does not use real traffic datasets or calibrated traffic measurements.
- Results represent performance within the custom simulation and should not be interpreted as real-world traffic improvements.

## Future Improvements

- Integrate SUMO for realistic traffic simulation.
- Explore multi-intersection traffic coordination.
- Incorporate real-world traffic datasets.
- Experiment with additional RL algorithms.
- Improve vehicle movement and traffic visualization.

## Author

**Digumurthy Sruthi Sarika**

M.Tech Artificial Intelligence  
Indian Institute of Technology Patna
