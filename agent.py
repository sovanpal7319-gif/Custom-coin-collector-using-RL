import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from dqn.model import DQNNet
from dqn.replay import ReplayBuffer


class DQNAgent:
    def __init__(self, state_dim, n_actions, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.n_actions = n_actions

        # Networks
        self.policy_net = DQNNet(state_dim, n_actions).to(self.device)
        self.target_net = DQNNet(state_dim, n_actions).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=1e-3)

        # Replay buffer
        self.memory = ReplayBuffer(capacity=50000)

        # Hyperparameters
        self.gamma = 0.99
        self.batch_size = 64
        self.warmup_steps = 2000

        # ε-greedy
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9995  # 🔥 slower decay

        # Target update
        self.update_steps = 0
        self.target_update_freq = 1000

    # ---------------------------------------------------------
    # SELECT ACTION
    # ---------------------------------------------------------
    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)

        state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state)
        return int(torch.argmax(q_values).item())

    # ---------------------------------------------------------
    # TRAIN STEP
    # ---------------------------------------------------------
    def train_step(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

        # 🔥 Warm-up phase
        if len(self.memory) < self.warmup_steps:
            return 0.0

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Q(s, a)
        q_values = self.policy_net(states).gather(1, actions)

        # Double DQN target
        with torch.no_grad():
            next_actions = torch.argmax(self.policy_net(next_states), dim=1, keepdim=True)
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            targets = rewards + self.gamma * next_q_values * (1 - dones)

        loss = F.mse_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()

        # 🔥 Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)

        self.optimizer.step()

        # Epsilon decay
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Target network update
        self.update_steps += 1
        if self.update_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()
