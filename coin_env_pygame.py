import gymnasium as gym
from gymnasium import spaces

import numpy as np
import pygame
import random

class CoinGridEnv(gym.Env):
    def __init__(self, rows=5, cols=5, n_coins=3, n_obstacles=4):
        self.rows = rows
        self.cols = cols
        self.n_coins = n_coins
        self.n_obstacles = n_obstacles

        self.start_pos = (0, 0)
        self.goal_pos = (rows - 1, cols - 1)

        self.reset()

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=0,
            high=max(self.rows, self.cols),
            shape=(2,),
            dtype=np.int32
        )



    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.agent_pos = list(self.start_pos)

        self.coins = set()
        while len(self.coins) < self.n_coins:
            r = random.randint(0, self.rows - 1)
            c = random.randint(0, self.cols - 1)
            if (r, c) != tuple(self.start_pos):
                self.coins.add((r, c))

        self.obstacles = set()
        while len(self.obstacles) < self.n_obstacles:
            r = random.randint(0, self.rows - 1)
            c = random.randint(0, self.cols - 1)
            if (r, c) != tuple(self.start_pos) and (r, c) not in self.coins:
                self.obstacles.add((r, c))

        return self._get_obs(), {}

    def _get_obs(self):
        """Return observation as a vector (agent row, agent col)."""
        return np.array(self.agent_pos, dtype=int)

    def step(self, action):
        # actions: 0=up 1=down 2=left 3=right
        moves = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1),
        }

        dr, dc = moves[action]
        nr = self.agent_pos[0] + dr
        nc = self.agent_pos[1] + dc

        reward = 0
        done = False

        # Check boundaries
        if 0 <= nr < self.rows and 0 <= nc < self.cols:
            self.agent_pos = [nr, nc]

        pos = tuple(self.agent_pos)

        # coin collected
        if pos in self.coins:
            reward = 10
            self.coins.remove(pos)

        # obstacle hit
        elif pos in self.obstacles:
            reward = -10
            done = True

        # Episode finishes when all coins collected
        if len(self.coins) == 0:
            reward = 20
            done = True

        return self._get_obs(), reward, done, False, {}


    def render(self, screen, cell_size=40):
        screen.fill((30, 30, 30))

        # draw grid
        for r in range(self.rows):
            for c in range(self.cols):
                rect = pygame.Rect(c * cell_size, r * cell_size, cell_size, cell_size)
                pygame.draw.rect(screen, (70, 70, 70), rect, 1)

        # draw coins
        for (r, c) in self.coins:
            pygame.draw.circle(screen,
                               (255, 215, 0),
                               (c * cell_size + 20, r * cell_size + 20),
                               12)

        # draw obstacles
        for (r, c) in self.obstacles:
            rect = pygame.Rect(c * cell_size + 5, r * cell_size + 5, cell_size - 10, cell_size - 10)
            pygame.draw.rect(screen, (200, 0, 0), rect)

        # draw agent
        a_r, a_c = self.agent_pos
        pygame.draw.circle(screen, (0, 200, 0),
                           (a_c * cell_size + 20, a_r * cell_size + 20), 15)

        pygame.display.flip()
