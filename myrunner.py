import numpy as np

import mycheckersenv
from myagent import ActorCriticAgent

NUM_EPISODES = 1000
GAMMA = 0.99
LR = 1e-3
PRINT_EVERY = 100
EVAL_EVERY = 100
EVAL_GAMES = 50
RENDER_EVERY = 200


def run_episode(env, agent, render=False):
    env.reset()

    log_probs = []
    values = []
    rewards = []

    for agent_name in env.agent_iter():
        obs, reward, terminated, truncated, info = env.last()

        rewards.append(float(reward))

        if terminated or truncated:
            env.step(None)
            continue

        mask = obs["action_mask"]
        observation = obs["observation"]

        action, lp, val = agent.select_action(observation, mask)

        log_probs.append(lp)
        values.append(val)

        if render:
            board_str = env.unwrapped.render()
            if board_str:
                print(board_str)

        env.step(action)

    return log_probs, values, rewards


def evaluate_win_rate(agent, num_games=50):
    eval_env = mycheckersenv.env()
    wins = 0

    for _ in range(num_games):
        eval_env.reset()
        p0_reward = 0.0

        for agent_name in eval_env.agent_iter():
            obs, reward, terminated, truncated, info = eval_env.last()

            if agent_name == "player_0":
                p0_reward += float(reward)

            if terminated or truncated:
                eval_env.step(None)
                continue

            mask = obs["action_mask"]
            observation = obs["observation"]

            if agent_name == "player_0":
                action, _, _ = agent.select_action(observation, mask)
            else:
                legal = np.where(mask == 1)[0]
                action = int(np.random.choice(legal))

            eval_env.step(action)

        if p0_reward > 0:
            wins += 1

    eval_env.close()
    return wins / num_games


def main():
    env = mycheckersenv.env()
    agent = ActorCriticAgent(obs_size=37, action_size=82, lr=LR)

    print("Starting self-play training...")
    print(f"Episodes: {NUM_EPISODES}, gamma: {GAMMA}, lr: {LR}")
    print("-" * 60)

    win_rates = []

    for episode in range(NUM_EPISODES):
        render = (episode % RENDER_EVERY == 0) and (episode > 0)

        log_probs, values, rewards = run_episode(env, agent, render=render)
        agent.update(log_probs, values, rewards, gamma=GAMMA)

        if episode % EVAL_EVERY == 0:
            win_rate = evaluate_win_rate(agent, num_games=EVAL_GAMES)
            win_rates.append((episode, win_rate))
            num_steps = len(log_probs)
            print(
                f"Episode {episode:5d} | steps: {num_steps:4d} | "
                f"win rate vs random: {win_rate:.0%}"
            )

    print("-" * 60)
    print("Training complete.")
    print(f"\nWin rate progression (vs random opponent, {EVAL_GAMES} games each):")
    for ep, wr in win_rates:
        bar = "#" * int(wr * 20)
        print(f"  Episode {ep:5d}: {wr:.0%} {bar}")

    print("\nSample game after training (trained agent = 'o', random = 'x'):")
    env_render = mycheckersenv.raw_env(render_mode="ansi")
    env_render.reset()
    step_count = 0
    for agent_name in env_render.agent_iter():
        obs, reward, terminated, truncated, info = env_render.last()
        if terminated or truncated:
            env_render.step(None)
            continue
        mask = obs["action_mask"]
        observation = obs["observation"]
        if agent_name == "player_0":
            action, _, _ = agent.select_action(observation, mask)
        else:
            legal = np.where(mask == 1)[0]
            action = int(np.random.choice(legal))
        if step_count % 5 == 0:
            board_str = env_render.render()
            print(f"\n--- Step {step_count} ({agent_name}) ---")
            print(board_str)
        env_render.step(action)
        step_count += 1
        if step_count > 40:
            print("(truncating display at 40 steps)")
            break
    env_render.close()


if __name__ == "__main__":
    main()
