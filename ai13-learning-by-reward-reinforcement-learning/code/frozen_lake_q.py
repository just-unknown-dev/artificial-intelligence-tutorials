# AI13 hands-on: Q-learning on FrozenLake. An agent learns to cross slippery ice from a single reward: 1 at the goal.
# Run:  python frozen_lake_q.py      (needs: pip install gymnasium numpy)

import gymnasium as gym
import numpy as np

env = gym.make("FrozenLake-v1")          # 4 x 4 ice, slippery, 100 moves max; reward 1 only at the goal
env.reset(seed=0)                        # seed the ice once, so reruns match
rng = np.random.default_rng(0)           # our own dice for exploring
Q = np.zeros((16, 4))                    # a score for every tile and move: left, down, right, up
alpha, gamma, epsilon = 0.1, 0.99, 1.0   # learning rate, discount, exploration rate

wins = 0
for episode in range(1, 10_001):
    state, _ = env.reset()
    done = False
    while not done:
        if rng.binomial(1, epsilon):     # explore: with probability epsilon, a random move
            action = rng.integers(4)
        else:                            # exploit: the best move so far
            action = Q[state].argmax()
        next_state, reward, ended, out_of_time, _ = env.step(action)
        target = reward + gamma * Q[next_state].max()          # holes and the goal keep Q = 0
        Q[state, action] += alpha * (target - Q[state, action])
        state, done = next_state, ended or out_of_time
    wins += reward
    epsilon = max(0.01, epsilon * 0.999)                       # explore less and less
    if episode % 2000 == 0:
        print(f"episodes {episode - 1999:,}-{episode:,}: reached the goal {wins / 2000:.1%}")
        wins = 0

tiles = env.unwrapped.desc.astype(str)                         # S start, F ice, H hole, G goal
moves = np.array(list("LDRU"))[Q.argmax(axis=1)].reshape(4, 4)
print("best move per tile:", *[" ".join(row) for row in np.where(np.isin(tiles, ["H", "G"]), tiles, moves)], sep="\n  ")
print("best score per tile:", *[" ".join(f"{v:.2f}" for v in row) for row in Q.max(axis=1).reshape(4, 4)], sep="\n  ")

goals = 0
for game in range(10_000):               # now no exploring: always the best move
    state, _ = env.reset()
    done = False
    while not done:
        state, reward, ended, out_of_time, _ = env.step(Q[state].argmax())
        done = ended or out_of_time
    goals += reward
print(f"greedy policy: reached the goal in {goals:,.0f} of 10,000 games")
