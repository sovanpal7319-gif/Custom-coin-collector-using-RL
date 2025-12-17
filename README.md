# 🎮 RL Coin Collector (Obstacle-Aware DQN)

A reinforcement learning project that trains an autonomous agent to navigate a continuous
2D environment, collect a target coin, and avoid static obstacles using a **Deep Q-Network (DQN)**.
The project emphasizes **state design**, **obstacle awareness**, and **stable learning**.

---

## 📌 Project Overview

This project implements a custom PyGame-based environment where an agent learns optimal
navigation behavior through interaction and reward feedback.
Unlike naïve formulations, the agent is provided with obstacle-awareness to ensure safe
and efficient movement toward the goal.

The project includes:
- A custom environment (no Gym templates)
- A DQN agent with experience replay and target network
- Training and evaluation scripts
- Visualization tools and reward analysis
- A reproducible experimental setup

---

## 🧠 Key Features

- ✅ Obstacle-aware state representation  
- ✅ Stable Deep Q-Learning (Double DQN)  
- ✅ Experience replay and target network  
- ✅ Interactive visualization with PyGame  
- ✅ Reward curve plotting  
- ✅ Clean modular codebase  

---

---

## 🗂️ Project Structure
```text
AI_Project/
│
├── dqn/
│   ├── __init__.py        # DQN module initialization
│   ├── agent.py           # DQN agent (action selection, training, epsilon-greedy)
│   ├── model.py           # Neural network architecture (Q-network)
│   └── replay.py          # Experience replay buffer
│
├── env/
│   ├── __init__.py        # Environment module initialization
│   └── coin_env_pygame.py # Grid-based coin collection environment (Gym-style)
│
├── venv/                  # Python virtual environment (not tracked in Git)
│
├── dqn_fast.pth           # Saved trained model (generated after training)
├── environment_overview.png  # Environment screenshot
├── play_visual.py         # Play/evaluate trained agent with visualization
├── plot_rewards.py        # Plot training reward curve
├── reward_curve.npy       # Logged episode rewards
├── reward_curve.png
├── train_fast.py          # Train DQN agent (saves model + reward curve)
├── utils.py               # Utility functions (debugging / visualization helpers)
└──  visual_env.py          # Continuous obstacle-aware PyGame environment


```
## ⚙️ Environment Description

### State Space (6D)
[dx, dy, danger_up, danger_down, danger_left, danger_right]


- `dx, dy`: normalized relative position of the coin  
- `danger_*`: binary indicators of imminent collision  

### Action Space
{UP, DOWN, LEFT, RIGHT}

### Reward Function

- `+10` for collecting the coin  
- `-1` for hitting an obstacle or wall  
- `-0.01` per step (efficiency penalty)  

### Episode Termination

- Coin collected  
- Obstacle or wall collision  
- Maximum step limit reached  

---

## 🤖 DQN Agent Details

- Neural network with two hidden layers (128 units each)
- Experience replay buffer (size: 50,000)
- Target network for stable Q-learning
- ε-greedy exploration with decay
- Double DQN target estimation

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies


```bash
pip install torch numpy pygame matplotlib tqdm gymnasium

```
Required packages:

torch

numpy

pygame

matplotlib

tqdm

### 2️⃣ Train the Agent

python train_fast.py
This will:

Train the DQN agent

Save the trained model as dqn_fast.pth

Save reward history as reward_curve.npy
### 3️⃣ Plot Training Rewards
python plot_rewards.py


This generates:

reward_curve.png

### 4️⃣ Play / Evaluate the Trained Agent
python play_visual.py


Controls:

T → Toggle AI / Manual mode

W A S D → Manual movement

R → Reset environment

## 📊 Results

Smooth and stable navigation behavior

Effective obstacle avoidance

Consistent coin collection

Clear convergence in reward curves

Example environment snapshot:

## 🧪 Key Learning Outcomes

Importance of state representation in reinforcement learning

Handling partial observability through feature engineering

Stabilizing DQN training in continuous environments

Practical trade-offs between realism and learnability

## 🔮 Future Improvements

Replace DQN with PPO for smoother continuous control

Introduce dynamic obstacles

Extend to multi-goal or multi-agent settings

Add curriculum learning

## 📚 References

Mnih et al., Human-level Control through Deep Reinforcement Learning, Nature (2015)

Sutton & Barto, Reinforcement Learning: An Introduction

PyTorch: https://pytorch.org

PyGame: https://www.pygame.org


## ⭐ Acknowledgements

This project was developed as part of an academic coursework on Artificial Intelligence.


