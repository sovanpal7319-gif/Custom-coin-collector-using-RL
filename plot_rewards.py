# plot_rewards.py
import numpy as np
import matplotlib.pyplot as plt

# Load saved reward data
rewards = np.load("reward_curve.npy")

# Moving average window
window = 50
moving_avg = np.convolve(
    rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(rewards, alpha=0.3, label="Episode Reward")
plt.plot(
    range(window - 1, len(moving_avg) + window - 1),
    moving_avg,
    linewidth=2,
    label=f"Moving Average ({window})"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Training Reward Curve")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("reward_curve.png", dpi=300)
plt.show()
