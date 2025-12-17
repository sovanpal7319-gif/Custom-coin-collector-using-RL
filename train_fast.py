# train_fast.py
import numpy as np
import torch
from collections import deque
from tqdm import trange

from visual_env import VisualEnv
from dqn.agent import DQNAgent


def train_fast(
    total_steps=180_000,
    log_interval=1_000,
    avg_window=50,
    seed=42
):
    # -------------------------
    # REPRODUCIBILITY
    # -------------------------
    np.random.seed(seed)
    torch.manual_seed(seed)

    # -------------------------
    # ENV + AGENT
    # -------------------------
    env = VisualEnv(play_mode=False)
    agent = DQNAgent(env.state_size, env.action_size)

    state = np.array(env.reset(), dtype=np.float32)

    episode_reward = 0.0
    episode = 1
    reward_history = deque(maxlen=avg_window)
    episode_rewards_log = []    # 🔥 LOG ALL EPISODE REWARDS
    last_loss = 0.0

    print("\n🚀 Starting DQN Training (OBSTACLE-AWARE)\n")

    pbar = trange(1, total_steps + 1, desc="Training")
    for step in pbar:

        # -------------------------
        # ACTION SELECTION
        # -------------------------
        if len(agent.memory) < agent.warmup_steps:
            action = np.random.randint(env.action_size)
        else:
            action = agent.select_action(state)

        # -------------------------
        # ENV STEP
        # -------------------------
        next_state, reward, done, _ = env.step(action)
        next_state = np.array(next_state, dtype=np.float32)

        # -------------------------
        # TRAIN STEP
        # -------------------------
        loss = agent.train_step(state, action, reward, next_state, done)
        if loss > 0:
            last_loss = loss

        state = next_state
        episode_reward += reward

        # -------------------------
        # EPISODE END
        # -------------------------
        if done:
            reward_history.append(episode_reward)
            episode_rewards_log.append(episode_reward)   # 🔥 SAVE REWARD
            avg_reward = np.mean(reward_history)

            pbar.write(
                f"🎯 Episode {episode:04d} | "
                f"Reward: {episode_reward:+.2f} | "
                f"Avg({avg_window}): {avg_reward:+.2f} | "
                f"eps={agent.epsilon:.3f}"
            )

            episode_reward = 0.0
            episode += 1
            state = np.array(env.reset(), dtype=np.float32)

        # -------------------------
        # LOGGING
        # -------------------------
        if step % log_interval == 0:
            pbar.write(
                f"[STEP {step:06d}] "
                f"eps={agent.epsilon:.3f} | "
                f"loss={last_loss:.4f}"
            )

    # -------------------------
    # SAVE MODEL + REWARD LOG
    # -------------------------
    torch.save(agent.policy_net.state_dict(), "dqn_fast.pth")
    np.save("reward_curve.npy", np.array(episode_rewards_log))

    print("\n💾 Model saved as dqn_fast.pth")
    print("💾 Reward curve saved as reward_curve.npy")
    print("🎉 Training finished successfully!")


if __name__ == "__main__":
    train_fast()
