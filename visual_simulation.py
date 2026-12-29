
import numpy as np
import pygame
from stable_baselines3 import PPO
from traffic_env import TrafficIntersectionEnv


# ---------------- CONFIGURATION ----------------

WIDTH, HEIGHT = 1000, 720
ROAD_WIDTH = 220
FPS = 60

STEP_INTERVAL = 700
YELLOW_DURATION = 600

BG = (48, 110, 65)
ROAD = (55, 55, 60)
WHITE = (245, 245, 245)

RED = (220, 55, 55)
YELLOW = (245, 195, 45)
GREEN = (45, 200, 90)
BLUE = (65, 145, 240)

ORANGE = (240, 150, 55)
PURPLE = (180, 100, 220)
LIGHT_YELLOW = (230, 220, 90)

PANEL = (30, 35, 42)

CONTROLLERS = [
    "Fixed-time",
    "PPO",
    "Q-learning"
]


# ---------------- Q-LEARNING STATE ----------------

def discretize(obs):

    queues = np.clip(obs[:4] * 60, 0, 60)

    bins = [
        int(np.digitize(q, [5, 15, 30]))
        for q in queues
    ]

    phase = int(obs[4] >= 0.5)
    timer = int(obs[5] >= 0.5)

    return tuple(bins + [phase, timer])


# ---------------- TEXT DRAWING ----------------

def draw_text(screen, text, x, y, size=22, color=WHITE):

    font = pygame.font.SysFont(
        "Arial",
        size,
        bold=True
    )

    rendered = font.render(
        str(text),
        True,
        color
    )

    screen.blit(rendered, (x, y))


# ---------------- MAIN SIMULATION ----------------

def main():

    pygame.init()

    screen = pygame.display.set_mode(
        (WIDTH, HEIGHT)
    )

    pygame.display.set_caption(
        "Intelligent Traffic Signal Control"
    )

    clock = pygame.time.Clock()

    # Load environment and trained models
    env = TrafficIntersectionEnv()

    obs, _ = env.reset(seed=42)

    ppo = PPO.load(
        "models/ppo_traffic_v2.zip"
    )

    q_table = np.load(
        "models/q_table.npy"
    )

    # Simulation variables
    controller_index = 0

    step_count = 0
    total_served = 0
    total_reward = 0.0

    last_step = pygame.time.get_ticks()

    yellow_until = 0
    previous_phase = int(env.phase)

    running = True

    # ---------------- RESET SIMULATION ----------------

    def reset_simulation():

        nonlocal obs
        nonlocal step_count
        nonlocal total_served
        nonlocal total_reward
        nonlocal last_step
        nonlocal yellow_until
        nonlocal previous_phase

        obs, _ = env.reset()

        step_count = 0
        total_served = 0
        total_reward = 0.0

        last_step = pygame.time.get_ticks()

        yellow_until = 0
        previous_phase = int(env.phase)

    # ---------------- SELECT CONTROLLER ----------------

    def choose_action():

        if controller_index == 0:

            # Fixed-time controller
            return (step_count // 10) % 2

        elif controller_index == 1:

            # PPO controller
            action, _ = ppo.predict(
                obs,
                deterministic=True
            )

            return int(action)

        else:

            # Q-learning controller
            state = discretize(obs)

            return int(
                np.argmax(q_table[state])
            )

    # ---------------- DRAW INTERSECTION ----------------

    def draw_intersection():

        screen.fill(BG)

        cx = WIDTH // 2
        cy = HEIGHT // 2

        now = pygame.time.get_ticks()

        # ---------------- ROADS ----------------

        pygame.draw.rect(
            screen,
            ROAD,
            (
                cx - ROAD_WIDTH // 2,
                0,
                ROAD_WIDTH,
                HEIGHT
            )
        )

        pygame.draw.rect(
            screen,
            ROAD,
            (
                0,
                cy - ROAD_WIDTH // 2,
                WIDTH,
                ROAD_WIDTH
            )
        )

        # Road markings
        for y in range(0, HEIGHT, 40):

            pygame.draw.line(
                screen,
                YELLOW,
                (cx, y),
                (cx, y + 20),
                2
            )

        for x in range(0, WIDTH, 40):

            pygame.draw.line(
                screen,
                YELLOW,
                (x, cy),
                (x + 20, cy),
                2
            )

        # ---------------- STOP LINES ----------------

        pygame.draw.line(
            screen,
            WHITE,
            (cx - 125, cy - 135),
            (cx - 15, cy - 135),
            4
        )

        pygame.draw.line(
            screen,
            WHITE,
            (cx + 15, cy + 135),
            (cx + 125, cy + 135),
            4
        )

        pygame.draw.line(
            screen,
            WHITE,
            (cx + 135, cy - 125),
            (cx + 135, cy - 15),
            4
        )

        pygame.draw.line(
            screen,
            WHITE,
            (cx - 135, cy + 15),
            (cx - 135, cy + 125),
            4
        )

        # ---------------- DIRECTIONS ----------------

        draw_text(
            screen, "NORTH",
            cx + 125, 15, 18
        )

        draw_text(
            screen, "SOUTH",
            cx - 185, HEIGHT - 65, 18
        )

        draw_text(
            screen, "EAST",
            WIDTH - 100, cy + 125, 18
        )

        draw_text(
            screen, "WEST",
            15, cy - 165, 18
        )

        # ---------------- TRAFFIC LIGHTS ----------------

        is_yellow = now < yellow_until

        if is_yellow:

            # Previous green direction gets yellow.
            # Opposite direction remains red.

            ns_color = (
                YELLOW if previous_phase == 0
                else RED
            )

            ew_color = (
                YELLOW if previous_phase == 1
                else RED
            )

        else:

            ns_color = (
                GREEN if env.phase == 0
                else RED
            )

            ew_color = (
                GREEN if env.phase == 1
                else RED
            )

        # NORTH signal
        pygame.draw.circle(
            screen,
            ns_color,
            (cx - 115, cy - 165),
            13
        )

        # SOUTH signal
        pygame.draw.circle(
            screen,
            ns_color,
            (cx + 115, cy + 165),
            13
        )

        # EAST signal
        pygame.draw.circle(
            screen,
            ew_color,
            (cx + 165, cy - 110),
            13
        )

        # WEST signal
        pygame.draw.circle(
            screen,
            ew_color,
            (cx - 165, cy + 110),
            13
        )

        # ---------------- VEHICLE ANIMATION ----------------

        queues = env.queues.tolist()

        # Queue order:
        # 0 = North
        # 1 = South
        # 2 = East
        # 3 = West

        car_colors = [
            BLUE,
            ORANGE,
            PURPLE,
            LIGHT_YELLOW
        ]

        # Smooth visual movement between simulation steps
        progress = min(
            (now - last_step) / STEP_INTERVAL,
            1.0
        )

        movement = progress * 25

        # NORTH: moves down during North-South green
        for i in range(queues[0]):

            x = cx - 75
            y = cy - 155 - i * 25

            if env.phase == 0 and not is_yellow:
                y += movement

            if 0 < y < HEIGHT - 15:

                pygame.draw.rect(
                    screen,
                    car_colors[0],
                    (x, y, 30, 19),
                    border_radius=5
                )

        # SOUTH: moves up during North-South green
        for i in range(queues[1]):

            x = cx + 40
            y = cy + 140 + i * 25

            if env.phase == 0 and not is_yellow:
                y -= movement

            if 15 < y < HEIGHT - 15:

                pygame.draw.rect(
                    screen,
                    car_colors[1],
                    (x, y, 30, 19),
                    border_radius=5
                )

        # EAST: moves left during East-West green
        for i in range(queues[2]):

            x = cx + 145 + i * 25
            y = cy - 75

            if env.phase == 1 and not is_yellow:
                x -= movement

            if 15 < x < WIDTH - 15:

                pygame.draw.rect(
                    screen,
                    car_colors[2],
                    (x, y, 19, 30),
                    border_radius=5
                )

        # WEST: moves right during East-West green
        for i in range(queues[3]):

            x = cx - 165 - i * 25
            y = cy + 40

            if env.phase == 1 and not is_yellow:
                x += movement

            if 15 < x < WIDTH - 15:

                pygame.draw.rect(
                    screen,
                    car_colors[3],
                    (x, y, 19, 30),
                    border_radius=5
                )

        # ---------------- INFORMATION PANEL ----------------

        pygame.draw.rect(
            screen,
            PANEL,
            (15, 15, 285, 175),
            border_radius=10
        )

        draw_text(
            screen,
            "TRAFFIC CONTROL",
            30, 27, 21
        )

        draw_text(
            screen,
            f"Controller: {CONTROLLERS[controller_index]}",
            30, 62, 17
        )

        draw_text(
            screen,
            f"Total queue: {sum(queues)}",
            30, 90, 17
        )

        draw_text(
            screen,
            f"Vehicles served: {total_served}",
            30, 117, 17
        )

        draw_text(
            screen,
            f"Simulation step: {step_count}",
            30, 144, 16
        )

        draw_text(
            screen,
            f"Reward: {total_reward:.1f}",
            30, 168, 16
        )

        # ---------------- CONTROLS PANEL ----------------

        pygame.draw.rect(
            screen,
            PANEL,
            (WIDTH - 295, 15, 280, 125),
            border_radius=10
        )

        draw_text(
            screen, "CONTROLS",
            WIDTH - 275, 27, 19
        )

        draw_text(
            screen, "1 - Fixed-time",
            WIDTH - 275, 57, 16
        )

        draw_text(
            screen, "2 - PPO",
            WIDTH - 275, 82, 16
        )

        draw_text(
            screen, "3 - Q-learning",
            WIDTH - 275, 107, 16
        )

        # ---------------- FOOTER ----------------

        draw_text(
            screen,
            "Press R to reset | ESC to exit",
            WIDTH // 2 - 150,
            HEIGHT - 30,
            17
        )

    # ---------------- MAIN LOOP ----------------

    while running:

        clock.tick(FPS)

        # Handle keyboard events
        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:

                    running = False

                elif event.key in (
                    pygame.K_1,
                    pygame.K_2,
                    pygame.K_3
                ):

                    controller_index = (
                        event.key - pygame.K_1
                    )

                    reset_simulation()

                elif event.key == pygame.K_r:

                    reset_simulation()

        now = pygame.time.get_ticks()

        # Run one environment step
        if now - last_step >= STEP_INTERVAL:

            last_step = now

            action = choose_action()

            old_phase = int(env.phase)

            next_obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Start yellow transition when phase changes
            if info["switched"]:

                previous_phase = old_phase

                yellow_until = (
                    now + YELLOW_DURATION
                )

            obs = next_obs

            step_count += 1

            total_served += info["vehicles_served"]

            total_reward += reward

            # Reset after an episode finishes
            if terminated or truncated:

                reset_simulation()

        # Draw updated intersection
        draw_intersection()

        pygame.display.flip()

    # ---------------- CLEANUP ----------------

    env.close()

    pygame.quit()


if __name__ == "__main__":

    main()
