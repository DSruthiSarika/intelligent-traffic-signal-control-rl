
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class TrafficIntersectionEnv(gym.Env):
    """
    Four-way traffic intersection simulator.

    One step represents 5 simulated seconds.
    Action 0: North-South green
    Action 1: East-West green
    """

    def __init__(
        self,
        episode_steps=120,
        arrival_rates=None,
        min_green_steps=2
    ):
        super().__init__()

        if episode_steps <= 0:
            raise ValueError("episode_steps must be positive")

        if min_green_steps < 0:
            raise ValueError("min_green_steps cannot be negative")

        self.episode_steps = episode_steps
        self.min_green_steps = min_green_steps

        self.arrival_rates = np.array(
            arrival_rates if arrival_rates is not None
            else [0.55, 0.55, 0.55, 0.55],
            dtype=float
        )

        if (
            self.arrival_rates.shape != (4,)
            or not np.all(np.isfinite(self.arrival_rates))
            or np.any(self.arrival_rates < 0)
        ):
            raise ValueError(
                "arrival_rates must contain four "
                "finite, non-negative values"
            )

        self.max_queue = 60

        # Two possible traffic signal phases
        self.action_space = spaces.Discrete(2)

        # Four queues + current phase + time since switch
        self.observation_space = spaces.Box(
            low=np.zeros(6, dtype=np.float32),
            high=np.ones(6, dtype=np.float32),
            dtype=np.float32
        )

    def _obs(self):

        return np.array(
            [
                *(self.queues / self.max_queue),
                float(self.phase),
                min(
                    self.steps_since_switch / 10,
                    1.0
                )
            ],
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.queues = self.np_random.integers(
            0, 4, size=4
        ).astype(np.int32)

        self.phase = 0
        self.steps_since_switch = 0
        self.t = 0

        return self._obs(), {}

    def step(self, action):

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError("Invalid traffic signal action")

        requested_action = action

        switched = False
        action_blocked = False

        # Enforce minimum green duration
        if action != self.phase:

            if self.steps_since_switch < self.min_green_steps:

                action_blocked = True
                self.steps_since_switch += 1

            else:

                self.phase = action
                self.steps_since_switch = 0
                switched = True

        else:

            self.steps_since_switch += 1

        # Generate arriving vehicles
        arrivals = self.np_random.poisson(
            self.arrival_rates
        )

        # Calculate dropped arrivals
        raw_queues = self.queues + arrivals

        dropped_arrivals = int(
            np.maximum(
                raw_queues - self.max_queue, 0
            ).sum()
        )

        self.queues = np.minimum(
            raw_queues,
            self.max_queue
        ).astype(np.int32)

        # Record queues before serving
        queues_before_service = self.queues.copy()

        # Serve vehicles from active green approaches
        if self.phase == 0:

            self.queues[0] = max(
                0, self.queues[0] - 2
            )

            self.queues[1] = max(
                0, self.queues[1] - 2
            )

        else:

            self.queues[2] = max(
                0, self.queues[2] - 2
            )

            self.queues[3] = max(
                0, self.queues[3] - 2
            )

        # Count vehicles served
        vehicles_served = int(
            (
                queues_before_service - self.queues
            ).sum()
        )

        total_queue = int(self.queues.sum())

        # Original reward function retained
        reward = -float(total_queue) - (
            0.5 if switched else 0.0
        )

        self.t += 1

        terminated = False
        truncated = self.t >= self.episode_steps

        info = {
            "total_queue": total_queue,
            "arrivals": int(arrivals.sum()),
            "arrivals_by_approach": arrivals.tolist(),
            "vehicles_served": vehicles_served,
            "dropped_arrivals": dropped_arrivals,
            "phase": self.phase,
            "switched": switched,
            "requested_action": requested_action,
            "action_blocked": action_blocked,
            "queue_by_approach": self.queues.tolist()
        }

        return (
            self._obs(),
            reward,
            terminated,
            truncated,
            info
        )
