# visual_env.py
import random
import numpy as np
import pygame


class VisualEnv:
    """
    OBSTACLE-AWARE ENVIRONMENT (DQN STABLE)
    - Agent sees danger
    - No blinking
    - Optimal paths learned
    """

    def __init__(self, width=800, height=600, size=40, n_obstacles=6, play_mode=False):
        self.WIDTH = width
        self.HEIGHT = height
        self.SIZE = size
        self.n_obstacles = n_obstacles
        self.play_mode = play_mode

        self.speed = 4
        self.action_size = 4
        self.state_size = 6   # 🔥 dx, dy + 4 danger flags

        pygame.init()
        self.reset()

    # -------------------------
    # SPAWNS
    # -------------------------
    def _spawn_player(self):
        return pygame.Rect(
            random.randint(self.SIZE, self.WIDTH - 2 * self.SIZE),
            random.randint(self.SIZE, self.HEIGHT - 2 * self.SIZE),
            self.SIZE, self.SIZE
        )

    def _spawn_coin(self):
        while True:
            rect = pygame.Rect(
                random.randint(self.SIZE, self.WIDTH - 2 * self.SIZE),
                random.randint(self.SIZE, self.HEIGHT - 2 * self.SIZE),
                self.SIZE, self.SIZE
            )
            if not rect.colliderect(self.player) and all(
                not rect.colliderect(o) for o in self.obstacles
            ):
                return rect

    # -------------------------
    # RESET
    # -------------------------
    def reset(self):
        self.player = self._spawn_player()

        self.obstacles = []
        for _ in range(self.n_obstacles):
            w = random.randint(self.SIZE, self.SIZE * 2)
            h = random.randint(self.SIZE, self.SIZE * 2)
            x = random.randint(0, self.WIDTH - w)
            y = random.randint(0, self.HEIGHT - h)
            self.obstacles.append(pygame.Rect(x, y, w, h))

        self.target = self._spawn_coin()
        self.coin_active = True

        self.steps = 0
        self.score = 0

        self.render_rect = self.player.copy()

        return self._get_state()

    # -------------------------
    # STATE (🔥 OBSTACLE-AWARE)
    # -------------------------
    def _get_state(self):
        px, py = self.player.centerx, self.player.centery
        tx, ty = self.target.centerx, self.target.centery

        dx = (tx - px) / self.WIDTH
        dy = (ty - py) / self.HEIGHT

        danger = []
        directions = [
            (0, -self.speed),  # UP
            (0, self.speed),   # DOWN
            (-self.speed, 0),  # LEFT
            (self.speed, 0)    # RIGHT
        ]

        for dxm, dym in directions:
            test = self.player.move(dxm, dym)
            hit_wall = (
                test.left < 0 or test.right > self.WIDTH or
                test.top < 0 or test.bottom > self.HEIGHT
            )
            hit_obs = any(test.colliderect(o) for o in self.obstacles)
            danger.append(1.0 if (hit_wall or hit_obs) else 0.0)

        return np.array([dx, dy] + danger, dtype=np.float32)

    # -------------------------
    # STEP
    # -------------------------
    def step(self, action):
        reward = -0.01
        done = False

        moves = {
            0: (0, -self.speed),
            1: (0, self.speed),
            2: (-self.speed, 0),
            3: (self.speed, 0)
        }

        dx, dy = moves[action]
        new_rect = self.player.move(dx, dy)
        new_rect.clamp_ip(pygame.Rect(0, 0, self.WIDTH, self.HEIGHT))

        # Invalid move → terminate episode
        if new_rect.topleft == self.player.topleft or any(
            new_rect.colliderect(o) for o in self.obstacles
        ):
            reward -= 1.0
            done = True
            return self._get_state(), reward, done, {}

        self.player = new_rect

        # Coin collected
        if self.player.colliderect(self.target):
            reward += 10.0
            self.score += 1
            done = True

            if self.play_mode:
                self.target = self._spawn_coin()
                done = False

        self.steps += 1
        if self.steps >= 300:
            done = True

        return self._get_state(), reward, done, {}

    # -------------------------
    # RENDER
    # -------------------------
    def render(self, screen):
        screen.fill((20, 20, 20))

        for obs in self.obstacles:
            pygame.draw.rect(screen, (140, 50, 50), obs)

        pygame.draw.circle(screen, (0, 180, 0),
                           self.target.center, self.SIZE // 2)

        alpha = 0.35
        self.render_rect.x += int((self.player.x - self.render_rect.x) * alpha)
        self.render_rect.y += int((self.player.y - self.render_rect.y) * alpha)

        pygame.draw.rect(screen, (0, 200, 255), self.render_rect)
