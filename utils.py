import time
import os

def visualize(env):
    size = env.size
    grid = [["." for _ in range(size)] for _ in range(size)]

    ax, ay = env.agent_pos
    grid[ax][ay] = "A"

    gx, gy = env.goal_pos
    grid[gx][gy] = "G"

    for c in env.coins:
        grid[c[0]][c[1]] = "C"

    for o in env.obstacles:
        grid[o[0]][o[1]] = "X"

    os.system("cls")
    for row in grid:
        print(" ".join(row))
    time.sleep(0.3)
