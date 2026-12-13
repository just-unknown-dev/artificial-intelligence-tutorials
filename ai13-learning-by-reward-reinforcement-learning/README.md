# AI13 · Learning by Reward: Reinforcement Learning

Episode 13 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. On slippery ice, a random agent reaches the goal 18 times in 1,000. After 10,000 tries of Q-learning: 7,384 goals in 10,000 test games (73.8%), with moves that look wrong. Rewards, return and discount, Bellman's equation, a real Q-learning update by hand, explore vs exploit, policy gradients, DQN, AlphaGo's move 37, self-play, and an agent that games its reward. Every number is real output from code you can run.

- The video: https://youtu.be/rHeKXy6AGzg
- The Short: https://youtube.com/shorts/C4Wgwv3YRdc
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`frozen_lake_q.py`**: Q-learning on FrozenLake. An agent learns to cross slippery ice from a single reward: 1 at the goal.

  ```
  python frozen_lake_q.py
  ```
  (Needs: pip install gymnasium numpy.)

## The files

| File | What it is |
|---|---|
| [`frozen_lake_q.py`](code/frozen_lake_q.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. |
| [`output_qlearning.txt`](code/output_qlearning.txt) | The saved output of `frozen_lake_q.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_reward_data.py`](code/make_reward_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
