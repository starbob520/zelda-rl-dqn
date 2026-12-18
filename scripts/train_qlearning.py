import os
import sys
import csv
import copy
import json
import time
import random
import platform
import argparse
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gymnasium as gym
import nesylink

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.wrappers import Task2RewardWrapper
from src.utils.obs import discretize_obs
from src.agents.q_learning import QLearningAgent


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def train_single_run(
    cfg: dict,
    seed: int,
    save_artifacts: bool = True,
    verbose: bool = True,
):
    set_seeds(seed)
    algo_name = "q_learning"
    q_cfg = copy.deepcopy(cfg["q_learning"])

    nesylink.register_gym_envs()
    env = gym.make(cfg["env_id"], observation_mode=cfg["observation_mode"])
    env = Task2RewardWrapper(env)

    n_actions = int(env.action_space.n)
    agent = QLearningAgent(n_actions, q_cfg, seed=seed)

    os.makedirs("results/logs", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)
    os.makedirs("results/models", exist_ok=True)
    model_path = f"results/models/{algo_name}_seed{seed}.pkl"

    rewards_history = []
    wins_history = []
    steps_history = []
    num_episodes = int(q_cfg["num_episodes"])
    best_score = (-1.0, -float("inf"))
    best_q_table = None

    if verbose:
        print(
            f"\nEntrenando Q-LEARNING TABULAR | seed={seed} | "
            f"{num_episodes} episodios | alpha={q_cfg['alpha']} | gamma={q_cfg['gamma']}"
        )

    t0 = time.perf_counter()

    for ep in range(1, num_episodes + 1):
        obs, info = env.reset(seed=seed + ep)
        state = discretize_obs(obs)
        done = False
        ep_reward = 0.0
        ep_steps = 0

        while not done:
            action = agent.select_action(state)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state = discretize_obs(next_obs)
            done = terminated or truncated

            agent.update(state, action, reward, next_state, float(terminated))

            state = next_state
            ep_reward += float(reward)
            ep_steps += 1

        game_info = info.get("game", {})
        won = int(game_info.get("world_completed", False) or game_info.get("exit_reached", False))
        rewards_history.append(float(ep_reward))
        wins_history.append(won)
        steps_history.append(ep_steps)

        if ep % 25 == 0 or ep == 1 or ep == num_episodes:
            mean_r = float(np.mean(rewards_history[-25:]))
            win_rate = float(np.mean(wins_history[-25:]) * 100.0)
            score = (win_rate, mean_r)
            tag = ""
            if ep >= 50 and score > best_score:
                best_score = score
                best_q_table = copy.deepcopy(agent.q_table)
                if save_artifacts:
                    agent.save(model_path)
                tag = " [MEJOR GUARDADO]"
            if verbose:
                print(
                    f"  Ep {ep:4d}/{num_episodes} | "
                    f"Retorno medio (25 ep): {mean_r:6.2f} | "
                    f"Éxito: {win_rate:5.1f}% | "
                    f"Estados: {len(agent.q_table):5d} | "
                    f"Eps: {agent.get_epsilon():.2f}{tag}"
                )

    train_time_sec = float(time.perf_counter() - t0)
    env.close()

    if best_q_table is None:
        best_q_table = copy.deepcopy(agent.q_table)
        if save_artifacts:
            agent.save(model_path)
    else:
        agent.q_table = best_q_table

    if save_artifacts:
        csv_path = f"results/logs/{algo_name}_seed{seed}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "reward", "won", "steps"])
            for i, (r, w, st) in enumerate(zip(rewards_history, wins_history, steps_history), start=1):
                writer.writerow([i, round(r, 4), w, st])

        meta = {
            "algo": algo_name,
            "seed": seed,
            "num_episodes": num_episodes,
            "total_steps": int(sum(steps_history)),
            "train_time_sec": round(train_time_sec, 2),
            "hardware": f"CPU ({platform.machine()}, {platform.system()})",
            "n_actions": n_actions,
            "q_table_states": len(agent.q_table),
            "q_learning_cfg": q_cfg,
        }
        meta_path = f"results/logs/{algo_name}_seed{seed}_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        plt.figure(figsize=(8, 4))
        plt.plot(rewards_history, alpha=0.3, label="Retorno por episodio")
        window = cfg.get("eval", {}).get("moving_avg_window", 20)
        if len(rewards_history) >= window:
            moving_avg = np.convolve(rewards_history, np.ones(window) / window, mode="valid")
            plt.plot(range(window, len(rewards_history) + 1), moving_avg, label=f"Media móvil ({window})")
        plt.xlabel("Episodio")
        plt.ylabel("Retorno por episodio")
        plt.title(f"Q-LEARNING TABULAR en Task2 (seed={seed})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/plots/{algo_name}_seed{seed}.png", dpi=150)
        plt.close()

        if verbose:
            print(
                f"  [FIN] Q-LEARNING seed={seed} en {train_time_sec:.1f}s "
                f"({len(agent.q_table)} estados) -> {model_path}"
            )

    return {
        "agent": agent,
        "rewards": rewards_history,
        "wins": wins_history,
        "steps": steps_history,
        "train_time_sec": train_time_sec,
    }


def main():
    parser = argparse.ArgumentParser(description="Entrena Q-Learning tabular con varias semillas.")
    parser.add_argument("--config", type=str, default="configs/task2.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seeds = args.seeds if args.seeds is not None else cfg.get("eval", {}).get("seeds", [cfg["seed"]])

    for seed in seeds:
        train_single_run(cfg, seed=seed, save_artifacts=True, verbose=True)


if __name__ == "__main__":
    main()
