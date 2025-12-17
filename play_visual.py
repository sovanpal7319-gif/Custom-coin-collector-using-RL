# play_visual.py
import pygame
import torch
import numpy as np

from visual_env import VisualEnv
from dqn.agent import DQNAgent

MODEL_FILE = "dqn_fast.pth"

# Action IDs
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


def main():
    pygame.init()

    # -------------------------
    # ENVIRONMENT
    # -------------------------
    env = VisualEnv(play_mode=True)
    screen = pygame.display.set_mode((env.WIDTH, env.HEIGHT))
    pygame.display.set_caption("RL Coin Collector (STABLE)")

    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 26)

    # -------------------------
    # LOAD AGENT
    # -------------------------
    agent = DQNAgent(env.state_size, env.action_size)
    agent.policy_net.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
    agent.policy_net.eval()

    # Small ε prevents greedy oscillation
    agent.epsilon = 0.02

    state = np.array(env.reset(), dtype=np.float32)

    # -------------------------
    # CONTROL MODE
    # -------------------------
    ai_mode = True
    running = True

    # -------------------------
    # SCORE
    # -------------------------
    score = 0

    # -------------------------
    # MAIN LOOP
    # -------------------------
    while running:
        # ---- EVENTS ----
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    state = np.array(env.reset(), dtype=np.float32)
                    score = 0  # reset score

                if event.key == pygame.K_t:
                    ai_mode = not ai_mode

        # ---- ACTION ----
        if ai_mode:
            action = agent.select_action(state)
        else:
            keys = pygame.key.get_pressed()
            if keys[pygame.K_w]:
                action = UP
            elif keys[pygame.K_s]:
                action = DOWN
            elif keys[pygame.K_a]:
                action = LEFT
            elif keys[pygame.K_d]:
                action = RIGHT
            else:
                action = None

        # ---- STEP ----
        if action is not None:
            next_state, reward, done, _ = env.step(action)
            state = np.array(next_state, dtype=np.float32)

            # Increase score ONLY when coin is collected
            if reward > 0:
                score += 10

            # Restart episode cleanly
            if done:
                state = np.array(env.reset(), dtype=np.float32)
                score = 0

        # ---- RENDER ----
        env.render(screen)

        screen.blit(
            font.render(f"Mode: {'AI' if ai_mode else 'MANUAL'}",
                        True, (0, 220, 255)),
            (10, 10)
        )

        screen.blit(
            font.render("R = Reset | T = Toggle AI",
                        True, (200, 200, 200)),
            (10, 35)
        )

        screen.blit(
            font.render(
                f"FPS: {int(clock.get_fps())} | Score: {score}",
                True, (200, 200, 0)
            ),
            (10, 60)
        )

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    main()
