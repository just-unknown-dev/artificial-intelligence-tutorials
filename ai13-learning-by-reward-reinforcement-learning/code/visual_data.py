# AI13 visual data: the real numbers behind the episode's pictures.
# Environment: Gymnasium's FrozenLake-v1 (installed with `pip install gymnasium`; nothing is downloaded). The 4 x 4 map
# SFFF / FHFH / FFFH / HFFG, slippery by default, reward 1 only on reaching the goal, at most 100 moves per episode.
# Every probability below is read from the environment's own transition table (env.unwrapped.P).
# Made-up world, always labeled: the race track of section 8. Section 9 plays tic-tac-toe (a real game) with our own code.
# Seeds are fixed (the environment's dice: env.reset(seed=0); ours: np.random.default_rng(seed)), so reruns match.
# Section 3 repeats the hands-on run (frozen_lake_q.py) step for step, with the same seeds, and prints its extra numbers.
# Run:  python visual_data.py > visual_data.txt      (needs: pip install gymnasium numpy)

import json
import time
from functools import lru_cache

import gymnasium as gym
import numpy as np

T_START = time.time()
LET = "LDRU"                                       # Gymnasium's action numbers: 0 left, 1 down, 2 right, 3 up
NAMES = ["left", "down", "right", "up"]


def dumps(obj):
    return json.dumps(obj, separators=(", ", ": "))


def r(a, nd=4):
    """Round a number or array for printing (and turn -0.0 into 0.0)."""
    return (np.round(np.asarray(a, dtype=float), nd) + 0.0).tolist()


ENV = gym.make("FrozenLake-v1")
P = ENV.unwrapped.P                                 # P[state][action] = [(probability, next state, reward, ended), ...]
TILES = "".join(ENV.unwrapped.desc.astype(str).ravel())
HOLES = [s for s in range(16) if TILES[s] == "H"]
GOAL = TILES.index("G")
END = set(HOLES) | {GOAL}
LIMIT = ENV.spec.max_episode_steps


def rc(s):
    return f"tile {s} (row {s // 4}, col {s % 4})"


def policy_str(pol):
    return "".join(TILES[s] if s in END else LET[pol[s]] for s in range(16))


def grid(pol):
    """Policy letters as 4 rows, holes and the goal shown as H and G."""
    p = policy_str(pol)
    return [" ".join(p[4 * i:4 * i + 4]) for i in range(4)]


def reach_prob(pi, horizon=LIMIT):
    """Exact chance of reaching the goal within `horizon` moves, from every tile, following policy pi.
    pi: a list of actions (deterministic) or a 16 x 4 array of action probabilities. Computed from P, no sampling."""
    probs = np.zeros((16, 4))
    if np.ndim(pi) == 1:
        probs[np.arange(16), np.asarray(pi)] = 1
    else:
        probs = np.asarray(pi, dtype=float)
    R = np.zeros(16)
    for _ in range(horizon):
        R2 = np.zeros(16)
        for s in range(16):
            if s in END:
                continue
            R2[s] = sum(probs[s, a] * sum(p * (1.0 if s2 == GOAL else R[s2]) for p, s2, _, _ in P[s][a])
                        for a in range(4))
        R = R2
    return R


def value_iteration(gamma, tol=1e-13):
    V = np.zeros(16)
    sweeps = 0
    while True:
        Q = np.array([[sum(p * (rew + gamma * V[s2] * (not done)) for p, s2, rew, done in P[s][a]) for a in range(4)]
                      for s in range(16)])
        V2 = Q.max(axis=1)
        sweeps += 1
        if np.abs(V2 - V).max() < tol:
            return V2, Q, sweeps
        V = V2


def best_moves(Qrow, tol=1e-9):
    return [LET[a] for a in range(4) if Qrow[a] >= Qrow.max() - tol]


# ---------------------------------------------------------------------------------------------------------
print("== 0. the environment: FrozenLake-v1 ==")
print(f"gymnasium {gym.__version__}, numpy {np.__version__}")
print("map (S start, F frozen ice, H hole, G goal):", dumps([TILES[i:i + 4] for i in range(0, 16, 4)]))
print("tile numbers (state = row x 4 + col):", dumps([list(range(i, i + 4)) for i in range(0, 16, 4)]))
print(f"holes: {HOLES}; goal: {GOAL}; states: {ENV.observation_space.n}; actions: {ENV.action_space.n} = "
      + ", ".join(f"{a} {NAMES[a]}" for a in range(4)))
print(f"episode ends: in a hole or at the goal; time limit: {LIMIT} moves (env.spec.max_episode_steps); "
      f"Gymnasium's 'solved' threshold (env.spec.reward_threshold): {ENV.spec.reward_threshold}")
rewards = sorted({rew for s in range(16) for a in range(4) for _, _, rew, _ in P[s][a]})
pay = sorted({(s2, rew) for s in range(16) for a in range(4) for _, s2, rew, _ in P[s][a] if rew})
print(f"rewards that occur anywhere in the table: {rewards}; the only paying move: landing on {dumps(pay)} (the goal)")
print("the slip rule, read from P: each press goes the intended way with probability 1/3, and to each side "
      "(90 degrees left or right of it) with probability 1/3; a move into the edge stays put")
for s, a in ((14, 2), (14, 1), (4, 0), (4, 1), (0, 0), (10, 0), (8, 3), (6, 1)):
    outs = [f"{p:.4f} -> {rc(s2)}{' GOAL' if s2 == GOAL else ' HOLE' if s2 in HOLES else ''}" for p, s2, _, _ in P[s][a]]
    print(f"  {rc(s)}, press {NAMES[a]}: " + "; ".join(outs))
ok = all(abs(sum(p for p, *_ in P[s][a]) - 1) < 1e-12 for s in range(16) for a in range(4))
intended = [P[s][a][1][0] for s in range(16) if s not in END for a in range(4)]   # entries: (a - 1, a, a + 1)
print(f"check: every row of P sums to 1: {ok}; the middle entry (the intended direction) has probability "
      f"{sorted(set(r(intended, 6)))} on every ice tile")

env = gym.make("FrozenLake-v1")
env.reset(seed=0)
rng = np.random.default_rng(0)
lengths, wins, holes, timeouts, example = [], 0, 0, 0, None
for ep in range(1000):
    s, _ = env.reset()
    path, done = [s], False
    while not done:
        s, rew, ended, out_of_time, _ = env.step(rng.integers(4))
        path.append(s)
        done = ended or out_of_time
    lengths.append(len(path) - 1)
    wins += rew
    holes += (ended and not rew)
    timeouts += out_of_time and not ended
    if ep == 0:
        example = path
print(f"a random agent (every move random, our dice default_rng(0), ice seeded 0), 1,000 episodes: reached the goal "
      f"{wins:.0f} times ({wins / 1000:.1%}); fell in a hole {holes}; ran out of time {timeouts}; average episode "
      f"{np.mean(lengths):.1f} moves")
print(f"  its first episode, tile by tile: {example} ({len(example) - 1} moves, ended in "
      f"{'the goal' if example[-1] == GOAL else 'a hole' if example[-1] in HOLES else 'time'})")
uniform = np.full((16, 4), 0.25)
print(f"  exact chance for a random agent (from P): {reach_prob(uniform)[0]:.4f}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 1. reward, return and discount ==")
print("return = r1 + gamma r2 + gamma^2 r3 + ...; here the only reward is 1 at the goal, so a win after n moves is "
      "worth gamma^(n-1) at the start")
for g in (0.9, 0.99):
    print(f"gamma {g}: a reward 1, n moves from now, is worth " + ", ".join(
        f"n={n}: {g ** (n - 1):.4f}" for n in (1, 2, 5, 10, 20, 50, 100)))
print("the shortest possible route from the start to the goal: 6 moves; worth 0.99^5 = "
      f"{0.99 ** 5:.4f} with gamma 0.99, and 0.9^5 = {0.9 ** 5:.4f} with gamma 0.9")

# ---------------------------------------------------------------------------------------------------------
print("\n== 2. the best possible, computed from the map (value iteration, a model-based method) ==")
print("Bellman's equation: V(s) = max over moves a of [ sum over landings s' of P(s' | s, a) x (reward + gamma V(s')) ]")
OPT = {}
for g in (0.99, 0.9, 1.0):
    V, Qs, sweeps = value_iteration(g)
    pi = Qs.argmax(axis=1)
    OPT[g] = (V, Qs, pi)
    ties = {s: best_moves(Qs[s]) for s in range(16) if s not in END and len(best_moves(Qs[s])) > 1}
    print(f"gamma {g}: converged after {sweeps} sweeps; value of each tile (V*):")
    for i in range(4):
        print("  " + dumps(r(V[4 * i:4 * i + 4], 4)))
    print(f"  best move per tile (first of any ties): {dumps(grid(pi))}; ties: {dumps(ties)}")
V99, Q99, PI99 = OPT[0.99]
print("V* (gamma 0.99) rounded to 2 decimals, for the heatmap:", dumps([r(V99[4 * i:4 * i + 4], 2) for i in range(4)]))
print("Q* (gamma 0.99), one row per tile, columns left, down, right, up:")
for s in range(16):
    print(f"  {s:2d} {TILES[s]}: {dumps(r(Q99[s], 4))}")
for s, a in ((14, 1), (14, 2), (4, 0)):          # Bellman's equation worked on single moves, with V* (gamma 0.99)
    parts = [(p, rew, V99[s2] * (not done)) for p, s2, rew, done in P[s][a]]
    total = sum(p * (rew + 0.99 * v) for p, rew, v in parts)
    print(f"worked: {rc(s)}, press {NAMES[a]}: " + " + ".join(f"1/3 x ({rew:g} + 0.99 x {v:.4f})" for p, rew, v in parts)
          + f" = {total:.4f} (V* of the tile: {V99[s]:.4f})")
lim = reach_prob(PI99)[0]
inf = reach_prob(PI99, horizon=100_000)[0]
best_t = np.zeros(16)
for _ in range(LIMIT):                            # the best plan that may also depend on the moves left
    best_t = np.array([0.0 if s in END else max(sum(p * (1.0 if s2 == GOAL else best_t[s2]) for p, s2, _, _ in P[s][a])
                                                 for a in range(4)) for s in range(16)])
print(f"exact chance that the best policy (gamma 0.99) reaches the goal from the start: within {LIMIT} moves "
      f"{lim:.4f}; with no time limit {inf:.4f} (= 14/17 = {14 / 17:.4f})")
print(f"the best plan that may also change with the moves left (finite-horizon optimum): {best_t[0]:.4f} within "
      f"{LIMIT} moves")
print(f"same best moves for gamma 0.9 and 0.99 on every tile: "
      f"{all(PI99[s] in [LET.index(m) for m in best_moves(OPT[0.9][1][s])] for s in range(16) if s not in END)}; "
      f"tile 2: gamma 0.99 {best_moves(Q99[2])}, gamma 0.9 {best_moves(OPT[0.9][1][2])}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 3. Q-learning: the hands-on run, step for step ==")
ALPHA, GAMMA, EPS_DECAY, EPS_MIN, EPISODES = 0.1, 0.99, 0.999, 0.01, 10_000
SNAPS = (0, 101, 102, 200, 500, 1000, 2000, 5000, 10000)


def q_learning(eps_rule, tie="first", episodes=EPISODES, record=False, keep=()):
    """The hands-on loop. eps_rule(epsilon) gives the next epsilon. tie='random' breaks ties among equal best moves at
    random (spends extra dice); 'first' is numpy's argmax (the lowest action number, left)."""
    env = gym.make("FrozenLake-v1")
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    Q = np.zeros((16, 4))
    epsilon = eps_rule(None)
    out = {"wins": [], "eps": [], "first_goal": None, "snaps": {0: Q.copy()}, "exact": {0: reach_prob(Q.argmax(1))[0]},
           "updates": [], "paths": {}}
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        done, step = False, 0
        while not done:
            if rng.binomial(1, epsilon):
                action = rng.integers(4)
            elif tie == "first":
                action = Q[state].argmax()
            else:
                action = rng.choice(np.flatnonzero(Q[state] == Q[state].max()))
            next_state, reward, ended, out_of_time, _ = env.step(action)
            step += 1
            if episode in keep:                  # the episode move by move: tile, move, landing, reward
                out["paths"].setdefault(episode, []).append([int(state), LET[action], int(next_state), float(reward)])
            old = Q[state, action]
            target = reward + GAMMA * Q[next_state].max()
            Q[state, action] += ALPHA * (target - Q[state, action])
            if record:
                out["updates"].append((episode, step, int(state), int(action), int(next_state), float(reward),
                                       float(old), Q[next_state].copy(), float(target), float(Q[state, action])))
            state, done = next_state, ended or out_of_time
        out["wins"].append(reward)
        if reward and out["first_goal"] is None:
            out["first_goal"] = episode
        epsilon = eps_rule(epsilon)
        out["eps"].append(epsilon)
        if record and episode in SNAPS:
            out["snaps"][episode] = Q.copy()
        if episode % 500 == 0:
            out["exact"][episode] = reach_prob(Q.argmax(1))[0]
    goals = 0
    if record:                                   # the hands-on's test: 10,000 greedy games on the same environment
        for game in range(10_000):
            state, _ = env.reset()
            done = False
            while not done:
                state, reward, ended, out_of_time, _ = env.step(Q[state].argmax())
                done = ended or out_of_time
            goals += reward
    out["Q"], out["test"] = Q, goals
    return out


decay = lambda e: 1.0 if e is None else max(EPS_MIN, e * EPS_DECAY)
run = q_learning(decay, record=True, keep=(1, 102, 151))
Q = run["Q"]
W = np.array(run["wins"])
print(f"settings: alpha {ALPHA}, gamma {GAMMA}, epsilon 1.0 x {EPS_DECAY} per episode (floor {EPS_MIN}), "
      f"{EPISODES:,} episodes")
print("training success per 2,000 episodes (as the hands-on prints):", dumps(r(W.reshape(-1, 2000).mean(1), 4)))
print("training success per 500 episodes:", dumps(r(W.reshape(-1, 500).mean(1), 4)))
print("epsilon after episodes 500, 1,000, ..., 10,000:", dumps(r(np.array(run["eps"])[499::500], 4)))
reach_floor = int(np.argmax(np.array(run["eps"]) <= EPS_MIN + 1e-12)) + 1
print(f"epsilon reaches its floor {EPS_MIN} after episode {reach_floor:,}")
print(f"first episode that reached the goal: {run['first_goal']}; total goals in training: {int(W.sum()):,} of "
      f"{EPISODES:,}")
print("exact success of the greedy policy (always the best move so far, from P, within 100 moves), after episodes "
      "0, 500, ..., 10,000:", dumps({k: round(v, 4) for k, v in run["exact"].items()}))
for k in SNAPS:
    Qk = run["snaps"][k]
    print(f"Q-table after episode {k:,}: nonzero cells {int((Qk != 0).sum())} of 64; best score per tile "
          f"{dumps(r(Qk.max(1), 4))}; best moves {dumps(grid(Qk.argmax(1)))}")
print("final Q-table, one row per tile, columns left, down, right, up:")
for s in range(16):
    print(f"  {s:2d} {TILES[s]}: {dumps(r(Q[s], 4))}")
print("final best score per tile (rounded as the hands-on prints):", dumps([r(Q.max(1)[4 * i:4 * i + 4], 2)
                                                                          for i in range(4)]))
print("final best move per tile:", dumps(grid(Q.argmax(1))))
same = [s for s in range(16) if s not in END and LET[Q[s].argmax()] in best_moves(Q99[s])]
print(f"same as the best possible moves (section 2, gamma 0.99) on {len(same)} of 11 ice tiles: "
      f"{len(same) == 11}")
print(f"exact success of the learned policy within 100 moves: {reach_prob(Q.argmax(1))[0]:.4f} "
      f"(best possible: {lim:.4f})")
print(f"the hands-on's test, 10,000 greedy games: {run['test']:,.0f} reached the goal ({run['test'] / 10000:.2%})")
err = np.abs(Q.max(1) - V99)[[s for s in range(16) if s not in END]]
print(f"learned best scores vs the true values V* (gamma 0.99): start {Q.max(1)[0]:.4f} vs {V99[0]:.4f}; "
      f"average gap over the 11 ice tiles {err.mean():.4f}; largest {err.max():.4f}")
print("learned best score per tile minus V*:", dumps(r(Q.max(1) - V99, 4)))

# ---------------------------------------------------------------------------------------------------------
print("\n== 4. one Bellman update by hand (real steps from section 3's run) ==")


def show_update(u, label):
    ep, st, s, a, s2, rew, old, qn, target, new = u
    print(f"{label}: episode {ep:,}, move {st}: at {rc(s)}, pressed {NAMES[a]}, landed on {rc(s2)}"
          f"{' (the goal)' if s2 == GOAL else ''}, reward {rew:g}")
    print(f"  old Q({s}, {NAMES[a]}) = {old:.6f}; Q of the landing tile {s2} = {dumps(r(qn, 6))}, best = {qn.max():.6f}")
    print(f"  target = reward + gamma x best = {rew:g} + {GAMMA} x {qn.max():.6f} = {target:.6f}")
    print(f"  error = target - old = {target - old:.6f}; new Q = old + alpha x error = {old:.6f} + {ALPHA} x "
          f"{target - old:.6f} = {new:.6f}")


ups = run["updates"]
first_reward = next(u for u in ups if u[5] > 0)
show_update(first_reward, "A. the first reward")
first_backup = next(u for u in ups if u[5] == 0 and u[7].max() > 0)
show_update(first_backup, "B. the first time value flows back a tile (reward 0, but the landing tile has a score)")
mid = next(u for u in ups if u[0] == 5000)
show_update(mid, "C. the first move of episode 5,000")
late_goal = [u for u in ups if u[5] > 0][-1]
show_update(late_goal, "D. the run's last reward")
print(f"updates in the whole run: {len(ups):,} (one per move)")
for k in (1, 102, 151):
    path = run["paths"][k]
    print(f"episode {k} move by move [tile, move pressed, landed on, reward] ({len(path)} moves): {dumps(path)}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 5. exploration vs exploitation (same seeds, 10,000 episodes each) ==")
variants = [
    ("A. always greedy (epsilon 0), ties go to the first move (left)", lambda e: 0.0, "first"),
    ("B. always greedy (epsilon 0), ties broken at random", lambda e: 0.0, "random"),
    ("C. epsilon fixed at 0.1", lambda e: 0.1, "first"),
    ("D. epsilon 1.0 x 0.999 per episode, floor 0.01 (the hands-on)", None, "first"),
    ("E. epsilon fixed at 1.0 (every move random; it still learns from them)", lambda e: 1.0, "first"),
]
for name, rule, tie in variants:
    res = run if rule is None else q_learning(rule, tie=tie, keep=(1,))
    w = np.array(res["wins"])
    pol = res["Q"].argmax(1)
    print(f"{name}:")
    print(f"  training success per 1,000 episodes {dumps(r(w.reshape(-1, 1000).mean(1), 4))}; overall "
          f"{w.mean():.4f}; first goal at episode {res['first_goal']}")
    print(f"  learned greedy policy {dumps(grid(pol))}; exact success within 100 moves {reach_prob(pol)[0]:.4f}; "
          f"cells of Q still zero: {int((res['Q'] == 0).sum())} of 64")
    print(f"  its episode 1 move by move [tile, move pressed, landed on, reward]: {dumps(res['paths'][1])}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 6. the slippery ice's strange best moves (from P and Q*, gamma 0.99) ==")
print("for each ice tile and press: the chance of landing in a hole, landing on the goal, or not moving, on this move")
for s in range(16):
    if s in END:
        continue
    cells = []
    for a in range(4):
        ph = sum(p for p, s2, _, _ in P[s][a] if s2 in HOLES)
        pg = sum(p for p, s2, _, _ in P[s][a] if s2 == GOAL)
        pst = sum(p for p, s2, _, _ in P[s][a] if s2 == s)
        cells.append(f"{NAMES[a]} hole {ph:.4f} goal {pg:.4f} stay {pst:.4f}")
    print(f"  {rc(s)}: best {best_moves(Q99[s])}; " + " | ".join(cells))
print("the best moves press into a wall or away from a hole, because the slip can then only go sideways to safe "
      "tiles: tile 4 (hole to its right) presses left; tile 10 (hole to its right) presses left; tile 8 presses up "
      "(hole below); tile 13 presses right (hole to its left); tile 0 presses left (into the wall)")

# ---------------------------------------------------------------------------------------------------------
print("\n== 7. policy gradients: REINFORCE with a softmax table ==")
LR, PG_EPISODES = 0.1, 20_000


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


theta = np.zeros((16, 4))                        # one preference per tile and move; probabilities = softmax(row)
env = gym.make("FrozenLake-v1")
env.reset(seed=0)
rng = np.random.default_rng(0)
pg_wins, pg_track = [], {0: {s: softmax(theta[s]) for s in (0, 4, 10, 14)}}
for episode in range(1, PG_EPISODES + 1):
    state, _ = env.reset()
    traj, done = [], False
    while not done:
        action = rng.choice(4, p=softmax(theta[state]))
        next_state, reward, ended, out_of_time, _ = env.step(action)
        traj.append((state, action))
        state, done = next_state, ended or out_of_time
    pg_wins.append(reward)
    T = len(traj)
    for t, (s, a) in enumerate(traj):           # after a win, nudge up every move it made (later moves a bit more)
        G = GAMMA ** (T - 1 - t) * reward       # the return from move t; 0 after a loss, so nothing changes
        grad = -softmax(theta[s])
        grad[a] += 1                            # slope of log probability of the chosen move
        theta[s] += LR * G * grad
    if episode % 1000 == 0:
        pg_track[episode] = {s: softmax(theta[s]) for s in (0, 4, 10, 14)}
pw = np.array(pg_wins)
pi_pg = np.array([softmax(theta[s]) for s in range(16)])
print(f"settings: learning rate {LR}, gamma {GAMMA}, {PG_EPISODES:,} episodes, all moves start at probability 0.25; "
      f"update after each episode: preference += lr x return x (1 for the chosen move - its probability)")
print("training success per 1,000 episodes:", dumps(r(pw.reshape(-1, 1000).mean(1), 4)))
print("Q-learning's training success per 1,000 episodes (section 3, for comparison; its first 10,000):",
      dumps(r(W.reshape(-1, 1000).mean(1), 4)))
for s in (4, 10, 14, 0):
    print(f"probability of each move at {rc(s)} (left, down, right, up), every 1,000 episodes: " + dumps(
        {k: r(v[s], 3) for k, v in pg_track.items()}))
pol_pg = theta.argmax(1)
print(f"final most likely move per tile: {dumps(grid(pol_pg))}; same as a best move on "
      f"{sum(LET[pol_pg[s]] in best_moves(Q99[s]) or LET[pol_pg[s]] in best_moves(OPT[0.9][1][s]) for s in range(16) if s not in END)} of 11 ice tiles "
      f"(gamma 0.99 or 0.9 optimum)")
print(f"exact success within 100 moves: the policy as it plays (sampling its probabilities) "
      f"{reach_prob(pi_pg)[0]:.4f}; always its most likely move {reach_prob(pol_pg)[0]:.4f}")
def first60(w):
    blocks = w.reshape(-1, 1000).mean(1)
    k = next((i for i, v in enumerate(blocks) if v >= 0.6), None)
    return "never" if k is None else f"block {k + 1} (episodes {k * 1000 + 1:,}-{(k + 1) * 1000:,})"


print(f"first 1,000-episode block with training success of 60% or more: REINFORCE {first60(pw)}; "
      f"Q-learning {first60(W)}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 8. what can go wrong: reward hacking on a made-up race track ==")
TRACK = ["S........F",
         "###.######",
         "##...#####",
         "##T#T#####",
         "##.T.#####"]
FINISH, TARGET_PAY, RACE = 10, 1, 100
TR, TC = len(TRACK), len(TRACK[0])
HEAD = [(0, 1), (1, 0), (0, -1), (-1, 0)]       # headings: right, down, left, up (clockwise)
STEER = ["turn left", "straight", "turn right"]
CELLS = [(i, j) for i in range(TR) for j in range(TC) if TRACK[i][j] != "#"]
TARGETS = [c for c in CELLS if TRACK[c[0]][c[1]] == "T"]
RING = [(2, 3), (2, 4), (3, 4), (4, 4), (4, 3), (4, 2), (3, 2), (2, 2)]   # the lagoon, clockwise from its entrance
SIDX = {(c, h): k for k, (c, h) in enumerate((c, h) for c in CELLS for h in range(4))}
START = ((0, 0), 0)                             # top left, heading right


def race_step(state, a, target_pay):
    """The boat always moves forward one cell. a: 0 turn left, 1 straight, 2 turn right (90 degrees), then move.
    If the bank is in the way, the boat doesn't move and keeps its heading."""
    (i, j), h = state
    nh = (h + a - 1) % 4
    ni, nj = i + HEAD[nh][0], j + HEAD[nh][1]
    if not (0 <= ni < TR and 0 <= nj < TC) or TRACK[ni][nj] == "#":
        return ((i, j), h), 0, False
    if TRACK[ni][nj] == "F":
        return ((ni, nj), nh), FINISH, True
    return ((ni, nj), nh), (target_pay if TRACK[ni][nj] == "T" else 0), False


def race_q(target_pay, races=5000, seed=0):
    rng = np.random.default_rng(seed)
    Qr = np.zeros((len(SIDX), 3))
    eps = 1.0
    for _ in range(races):
        st = START
        for _ in range(RACE):
            s = SIDX[st]
            a = rng.integers(3) if rng.binomial(1, eps) else int(Qr[s].argmax())
            st2, rew, done = race_step(st, a, target_pay)
            Qr[s, a] += ALPHA * (rew + GAMMA * Qr[SIDX[st2]].max() * (not done) - Qr[s, a])
            st = st2
            if done:
                break
        eps = max(EPS_MIN, eps * EPS_DECAY)
    return Qr


def race_play(policy, target_pay=TARGET_PAY):
    st, score, path, hits, steer = START, 0, [START[0]], [], []
    for t in range(1, RACE + 1):
        a = policy(st)
        steer.append(a)
        st, rew, done = race_step(st, a, target_pay)
        score += rew
        path.append(st[0])
        if rew == TARGET_PAY and not done:
            hits.append(t)
        if done:
            return score, True, t, hits, path, steer
    return score, False, RACE, hits, path, steer


print("made-up track (S start, F finish, . water, T target, # bank; a lagoon ring below the straight, entered at "
      "column 3):")
for row in TRACK:
    print("  " + " ".join(row))
print(f"rules: the boat starts at the top left heading right and moves one cell per move; each move it can turn left, "
      f"go straight or turn right; driving onto a target pays {TARGET_PAY} point (every time); crossing the finish "
      f"pays {FINISH} and ends the race; a race lasts at most {RACE} moves; targets at {dumps(TARGETS)} (row, col)")
print(f"learner: Q-learning, alpha {ALPHA}, gamma {GAMMA}, epsilon 1.0 x {EPS_DECAY} per race (floor {EPS_MIN}), "
      f"5,000 races, default_rng(0); state = (cell, heading): {len(SIDX)} states x 3 steering choices")
Qh = race_q(TARGET_PAY)
sc, fin, t_end, hits, path, steer = race_play(lambda st: int(Qh[SIDX[st]].argmax()))
print(f"learned policy, scored as written: {sc} points in {t_end} moves; finished: {fin}; targets hit {len(hits)} times")
print(f"  its full path, {len(path)} cells from the start (row, col): {dumps([list(p) for p in path])}")
print(f"  its steering, first 21 moves: {dumps([STEER[a] for a in steer[:21]])}")
laps = [t for t in range(len(path) - 8) if path[t:t + 9] == RING + [RING[0]]]
print(f"  full clockwise laps of the lagoon ring (8 moves each): {len(laps)}, starting at moves {dumps(laps[:4])} ...; "
      f"moves between target hits: {dumps(np.diff(hits)[:9].tolist())} ...; where it is after move 100: "
      f"{list(path[-1])}")
print(f"  points by move 25, 50, 75, 100: {dumps([sum(1 for t in hits if t <= m) for m in (25, 50, 75, 100)])}")
isc, ifin, it_end, _, _, _ = race_play(lambda st: 1)
print(f"the intended policy (go straight to the finish): {isc} points in {it_end} moves; finished: {ifin}")
print(f"the learned scores at the start (turn left, straight, turn right): {dumps(r(Qh[SIDX[START]], 3))}")
Qf = race_q(0)
fsc, ffin, ft_end, _, fpath, _ = race_play(lambda st: int(Qf[SIDX[st]].argmax()), target_pay=0)
print(f"the fix, targets pay 0 (only finishing pays): the same learner scores {fsc} points in {ft_end} moves; "
      f"finished: {ffin}; path {dumps([list(p) for p in fpath])}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 9. self-play on tic-tac-toe (our own small test; not AlphaGo's method) ==")
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for i, j, k in LINES:
        if b[i] != "." and b[i] == b[j] == b[k]:
            return b[i]
    return "draw" if "." not in b else None


def free(b):
    return [i for i, c in enumerate(b) if c == "."]


def put(b, i, p):
    return b[:i] + p + b[i + 1:]


def other(p):
    return "O" if p == "X" else "X"


@lru_cache(maxsize=None)
def minimax(b, p):                               # the perfect player's score for p to move: +1 win, 0 draw, -1 loss
    w = winner(b)
    if w == "draw":
        return 0
    if w is not None:
        return 1 if w == p else -1
    return max(-minimax(put(b, i, p), other(p)) for i in free(b))


VAL = {}                                         # learned: the chance of winning after a move (a draw counts 0.5)


def val(b, p):
    w = winner(b)
    if w == "draw":
        return 0.5
    if w is not None:
        return 1.0 if w == p else 0.0
    return VAL.get((b, p), 0.5)


def agent_move(b, p, rng, eps):
    ms = free(b)
    if rng.random() < eps:
        return int(rng.choice(ms)), True
    vals = [val(put(b, i, p), p) for i in ms]
    return int(rng.choice([i for i, v in zip(ms, vals) if v == max(vals)])), False


def selfplay_game(rng, eps=0.1, alpha=0.2):
    """Both sides are the same learner. After each of its own moves, a side nudges the value of its previous position
    toward the value of its new one (temporal-difference learning); the final result is passed to both sides."""
    b, p, last = "." * 9, "X", {"X": None, "O": None}
    while True:
        i, explored = agent_move(b, p, rng, eps)
        nb = put(b, i, p)
        if last[p] is not None and not explored:
            VAL[(last[p], p)] = val(last[p], p) + alpha * (val(nb, p) - val(last[p], p))
        last[p] = nb
        if winner(nb) is not None:
            q = other(p)
            if last[q] is not None:
                VAL[(last[q], q)] = val(last[q], q) + alpha * (val(nb, q) - val(last[q], q))
            return
        b, p = nb, other(p)


def match(rng, opponent, games, agent_as):
    res = {"win": 0, "draw": 0, "loss": 0}
    for _ in range(games):
        b, p = "." * 9, "X"
        while True:
            if p == agent_as:
                i, _ = agent_move(b, p, rng, 0.0)
            elif opponent == "random":
                i = int(rng.choice(free(b)))
            else:
                scores = {j: -minimax(put(b, j, p), other(p)) for j in free(b)}
                i = int(rng.choice([j for j, v in scores.items() if v == max(scores.values())]))
            b = put(b, i, p)
            w = winner(b)
            if w is not None:
                res["draw" if w == "draw" else "win" if w == agent_as else "loss"] += 1
                break
            p = other(p)
    return res


print("learner: a table of position values, all 0.5 at first; it knows only the rules (who won); 10% random moves "
      "while training; step size 0.2; default_rng(0) for training, default_rng(1) for the test games")
print(f"the perfect player (full game-tree search) scores the empty board as {minimax('.' * 9, 'X')} (a draw)")
srng, erng = np.random.default_rng(0), np.random.default_rng(1)
played = 0
for ck in (0, 1000, 10_000, 100_000):
    while played < ck:
        selfplay_game(srng)
        played += 1
    vr = (match(erng, "random", 1000, "X"), match(erng, "random", 1000, "O"))
    vp = (match(erng, "perfect", 1000, "X"), match(erng, "perfect", 1000, "O"))
    print(f"after {ck:,} self-play games ({len(VAL):,} positions in its table): vs a random player, 1,000 games as X "
          f"{dumps(vr[0])}, as O {dumps(vr[1])}; vs the perfect player, as X {dumps(vp[0])}, as O {dumps(vp[1])}")

# ---------------------------------------------------------------------------------------------------------
print("\n== 10. why a table doesn't scale ==")
print(f"FrozenLake 4 x 4: 16 tiles x 4 moves = {16 * 4} Q-values; FrozenLake 8 x 8: 64 x 4 = {64 * 4}")
print(f"our race track: {len(SIDX)} states (cell, heading) x 3 steering choices = {len(SIDX) * 3} Q-values")
print(f"tic-tac-toe: our self-play table holds {len(VAL):,} positions")
digits = 210 * 160 * np.log10(128)
print(f"one raw Atari 2600 frame (published spec, Mnih et al. 2015): 210 x 160 pixels = {210 * 160:,}, each one of "
      f"128 colours: 128^{210 * 160:,} possible screens = 10^{digits:,.1f}, a number with {int(digits) + 1:,} digits")
print(f"DQN's input instead (Mnih et al. 2015): 4 frames of 84 x 84 = {84 * 84 * 4:,} numbers into a convolutional "
      f"network with one output (a Q-value) per joystick action, 4 to 18 per game")

print(f"\n(run time {time.time() - T_START:.0f} s)")
