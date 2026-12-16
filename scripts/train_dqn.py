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
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gymnasium as gym
import nesylink

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.wrappers import Task2RewardWrapper
from src.utils.obs import flatten_obs
from src.agents.dqn import DQNAgent


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_single_run(
    cfg: dict,
    algo_name: str,
    seed: int,
    save_artifacts: bool = True,
    verbose: bool = True,
):
    set_seeds(seed)
    dqn_cfg = copy.deepcopy(cfg["dqn"])
    dqn_cfg["double_dqn"] = (algo_name == "double_dqn")

    nesylink.register_gym_envs()
    env = gym.make(cfg["env_id"], observation_mode=cfg["observation_mode"])
    env = Task2RewardWrapper(env)

    obs, _ = env.reset(seed=seed)
    obs_dim = int(flatten_obs(obs).shape[0])
    n_actions = int(env.action_space.n)

    agent = DQNAgent(obs_dim, n_actions, dqn_cfg)

    os.makedirs("results/logs", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)
    os.makedirs("results/models", exist_ok=True)
    model_path = f"results/models/{algo_name}_seed{seed}.pt"

    rewards_history = []
    wins_history = []
    steps_history = []
    num_episodes = int(dqn_cfg["num_episodes"])
    best_score = (-1.0, -float("inf"))
    best_state_dict = None

    if verbose:
        print(
            f"\nEntrenando {algo_name.upper()} | seed={seed} | "
            f"{num_episodes} episodios | obs_dim={obs_dim}"
        )

    t0 = time.perf_counter()

    for ep in range(1, num_episodes + 1):
        obs, info = env.reset(seed=seed + ep)
        state = flatten_obs(obs)
        done = False
        ep_reward = 0.0
        ep_steps = 0

        while not done:
            action = agent.select_action(state)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state = flatten_obs(next_obs)
            done = terminated or truncated

            agent.store(state, action, reward, next_state, float(terminated))
            agent.update()

            state = next_state
            ep_reward += reward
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
                best_state_dict = copy.deepcopy(agent.q_net.state_dict())
                if save_artifacts:
                    torch.save(best_state_dict, model_path)
                tag = " [MEJOR GUARDADO]"
            if verbose:
                print(
                    f"  Ep {ep:4d}/{num_episodes} | "
                    f"Retorno medio (25 ep): {mean_r:6.2f} | "
                    f"Éxito: {win_rate:5.1f}% | "
                    f"Eps: {agent.get_epsilon():.2f}{tag}"
                )

    train_time_sec = float(time.perf_counter() - t0)
    env.close()

    if best_state_dict is None:
        best_state_dict = copy.deepcopy(agent.q_net.state_dict())
        if save_artifacts:
            torch.save(best_state_dict, model_path)
    else:
        agent.q_net.load_state_dict(best_state_dict)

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
            "obs_dim": obs_dim,
            "n_actions": n_actions,
            "dqn_cfg": dqn_cfg,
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
        plt.title(f"{algo_name.upper()} en Task2 (seed={seed})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/plots/{algo_name}_seed{seed}.png", dpi=150)
        plt.close()

        if verbose:
            print(f"  [FIN] {algo_name.upper()} seed={seed} en {train_time_sec:.1f}s -> {model_path}")

    return {
        "agent": agent,
        "rewards": rewards_history,
        "wins": wins_history,
        "steps": steps_history,
        "train_time_sec": train_time_sec,
    }


def main():
    parser = argparse.ArgumentParser(description="Entrena DQN y/o Double DQN con varias semillas.")
    parser.add_argument("--config", type=str, default="configs/task2.yaml")
    parser.add_argument("--algo", type=str, choices=["dqn", "double_dqn", "both"], default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seeds = args.seeds if args.seeds is not None else cfg.get("eval", {}).get("seeds", [cfg["seed"]])
    algos = ["dqn", "double_dqn"] if args.algo == "both" else [args.algo]

    for algo in algos:
        for seed in seeds:
            train_single_run(cfg, algo_name=algo, seed=seed, save_artifacts=True, verbose=True)


if __name__ == "__main__":
    main()
