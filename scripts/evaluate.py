import os
import sys
import csv
import copy
import json
import platform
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
from src.utils.obs import flatten_obs, discretize_obs
from src.agents.dqn import DQNAgent
from src.agents.q_learning import QLearningAgent


def evaluate_policy(
    env,
    agent=None,
    num_episodes: int = 30,
    eval_seed_base: int = 10000,
    obs_fn=flatten_obs,
):
    """Evalúa un agente en modo voraz (epsilon=0) o aleatorio si agent es None."""
    returns = []
    wins = []
    lengths = []
    n_actions = int(env.action_space.n)

    for ep in range(num_episodes):
        ep_seed = eval_seed_base + ep
        rng = np.random.default_rng(ep_seed)
        obs, info = env.reset(seed=ep_seed)
        state = obs_fn(obs)
        done = False
        ep_reward = 0.0
        steps = 0

        while not done:
            if agent is None:
                action = int(rng.integers(0, n_actions))
            else:
                action = agent.select_action(state, eval_mode=True)

            obs, reward, terminated, truncated, info = env.step(action)
            state = obs_fn(obs)
            done = terminated or truncated
            ep_reward += float(reward)
            steps += 1

        game_info = info.get("game", {})
        won = int(game_info.get("world_completed", False) or game_info.get("exit_reached", False))
        returns.append(ep_reward)
        wins.append(won)
        lengths.append(steps)

    return returns, wins, lengths


def compute_sample_efficiency(rewards, threshold: float, window: int = 20):
    """Devuelve el primer episodio cuya media móvil alcanza el umbral (o None si no llega)."""
    if len(rewards) < window:
        return None
    moving_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")
    hits = np.where(moving_avg >= threshold)[0]
    if len(hits) == 0:
        return None
    return int(hits[0] + window)


def load_training_curves(algo_name: str, seeds: list, threshold: float, window: int):
    curves = []
    times = []
    efficiencies = []
    hardware = f"CPU ({platform.machine()}, {platform.system()})"

    for seed in seeds:
        csv_path = f"results/logs/{algo_name}_seed{seed}.csv"
        if not os.path.exists(csv_path):
            train_script = "scripts/train_qlearning.py" if algo_name == "q_learning" else "scripts/train_dqn.py"
            raise FileNotFoundError(
                f"Falta {csv_path}. Ejecuta primero: python {train_script}"
            )
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rewards = [float(row["reward"]) for row in reader]
        curves.append(rewards)
        efficiencies.append(compute_sample_efficiency(rewards, threshold, window))

        meta_path = f"results/logs/{algo_name}_seed{seed}_meta.json"
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            times.append(float(meta.get("train_time_sec", 0.0)))
            hardware = meta.get("hardware", hardware)

    return curves, times, efficiencies, hardware


def main():
    with open("configs/task2.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    eval_cfg = cfg.get("eval", {})
    seeds = eval_cfg.get("seeds", [cfg["seed"]])
    num_eval_eps = int(eval_cfg.get("num_episodes", 30))
    threshold = float(eval_cfg.get("sample_efficiency_threshold", 50.0))
    window = int(eval_cfg.get("moving_avg_window", 20))

    nesylink.register_gym_envs()
    env = gym.make(cfg["env_id"], observation_mode=cfg["observation_mode"])
    env = Task2RewardWrapper(env)

    obs, _ = env.reset(seed=cfg["seed"])
    obs_dim = int(flatten_obs(obs).shape[0])
    n_actions = int(env.action_space.n)

    summary_rows = []
    curves_by_algo = {}

    # 1. Baseline aleatorio en las mismas condiciones
    rand_returns, rand_wins, rand_lens = evaluate_policy(
        env, agent=None, num_episodes=num_eval_eps, eval_seed_base=10000
    )
    rand_mean = float(np.mean(rand_returns))
    rand_std = float(np.std(rand_returns))
    summary_rows.append({
        "method": "Baseline Aleatorio",
        "seeds": len(seeds),
        "eval_episodes_total": num_eval_eps,
        "eval_return_mean": round(rand_mean, 2),
        "eval_return_std": round(rand_std, 2),
        "win_rate_pct": round(float(np.mean(rand_wins) * 100.0), 1),
        "mean_ep_steps": round(float(np.mean(rand_lens)), 1),
        "episodes_to_threshold": "N/A",
        "train_time_sec_mean": 0.0,
        "hardware": f"CPU ({platform.machine()}, {platform.system()})",
    })

    # 2. Evaluación separada (epsilon=0) de Q-Learning tabular
    q_curves, q_times, q_effs, q_hw = load_training_curves(
        "q_learning", seeds, threshold, window
    )
    curves_by_algo["Q-Learning"] = q_curves

    q_returns, q_wins, q_lens = [], [], []
    for seed in seeds:
        model_path = f"results/models/q_learning_seed{seed}.pkl"
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Falta {model_path}. Ejecuta primero: python scripts/train_qlearning.py"
            )
        agent = QLearningAgent(n_actions, cfg["q_learning"], seed=seed)
        agent.load(model_path)

        rets, ws, ls = evaluate_policy(
            env,
            agent=agent,
            num_episodes=num_eval_eps,
            eval_seed_base=10000,
            obs_fn=discretize_obs,
        )
        q_returns.extend(rets)
        q_wins.extend(ws)
        q_lens.extend(ls)

    valid_q_eff = [e for e in q_effs if e is not None]
    if valid_q_eff:
        q_eff_str = f"{np.mean(valid_q_eff):.1f} ({len(valid_q_eff)}/{len(seeds)} semillas)"
    else:
        q_eff_str = f"No alcanzado (>{cfg['q_learning']['num_episodes']})"

    summary_rows.append({
        "method": "Q-Learning",
        "seeds": len(seeds),
        "eval_episodes_total": len(q_returns),
        "eval_return_mean": round(float(np.mean(q_returns)), 2),
        "eval_return_std": round(float(np.std(q_returns)), 2),
        "win_rate_pct": round(float(np.mean(q_wins) * 100.0), 1),
        "mean_ep_steps": round(float(np.mean(q_lens)), 1),
        "episodes_to_threshold": q_eff_str,
        "train_time_sec_mean": round(float(np.mean(q_times)), 1) if q_times else 0.0,
        "hardware": q_hw,
    })

    # 3. Evaluación separada (epsilon=0) de DQN y Double DQN
    for algo_name, label in [("dqn", "DQN"), ("double_dqn", "Double DQN")]:
        curves, times, efficiencies, hardware = load_training_curves(
            algo_name, seeds, threshold, window
        )
        curves_by_algo[label] = curves

        all_returns = []
        all_wins = []
        all_lens = []

        for seed in seeds:
            model_path = f"results/models/{algo_name}_seed{seed}.pt"
            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"Falta {model_path}. Ejecuta primero: python scripts/train_dqn.py"
                )
            dqn_cfg = copy.deepcopy(cfg["dqn"])
            dqn_cfg["double_dqn"] = (algo_name == "double_dqn")
            agent = DQNAgent(obs_dim, n_actions, dqn_cfg)
            agent.q_net.load_state_dict(torch.load(model_path, map_location="cpu"))
            agent.q_net.eval()

            rets, ws, ls = evaluate_policy(
                env,
                agent=agent,
                num_episodes=num_eval_eps,
                eval_seed_base=10000,
                obs_fn=flatten_obs,
            )
            all_returns.extend(rets)
            all_wins.extend(ws)
            all_lens.extend(ls)

        valid_eff = [e for e in efficiencies if e is not None]
        if valid_eff:
            eff_str = f"{np.mean(valid_eff):.1f} ({len(valid_eff)}/{len(seeds)} semillas)"
        else:
            eff_str = f"No alcanzado (>{cfg['dqn']['num_episodes']})"

        summary_rows.append({
            "method": label,
            "seeds": len(seeds),
            "eval_episodes_total": len(all_returns),
            "eval_return_mean": round(float(np.mean(all_returns)), 2),
            "eval_return_std": round(float(np.std(all_returns)), 2),
            "win_rate_pct": round(float(np.mean(all_wins) * 100.0), 1),
            "mean_ep_steps": round(float(np.mean(all_lens)), 1),
            "episodes_to_threshold": eff_str,
            "train_time_sec_mean": round(float(np.mean(times)), 1) if times else 0.0,
            "hardware": hardware,
        })

    env.close()

    # Guardar tabla final en CSV y JSON
    os.makedirs("results/logs", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    csv_out = "results/logs/eval_summary.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_out = "results/logs/eval_summary.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "eval_episodes_per_seed": num_eval_eps,
                "seeds": seeds,
                "sample_efficiency_threshold": threshold,
                "moving_avg_window": window,
                "results": summary_rows,
            },
            f,
            indent=2,
        )

    # Imprimir tabla resumen en terminal
    print("\n================ TABLA FINAL DE EVALUACIÓN (epsilon = 0) ================")
    print(f"Umbral de eficiencia de muestras: media móvil ({window} ep) >= {threshold:.1f}")
    print(f"{'Método':<20} | {'Retorno (media ± std)':<22} | {'Éxito':<8} | {'Eficiencia':<22} | {'Tiempo (s)'}")
    print("-" * 92)
    for r in summary_rows:
        ret_str = f"{r['eval_return_mean']:6.2f} ± {r['eval_return_std']:5.2f}"
        print(
            f"{r['method']:<20} | {ret_str:<22} | {r['win_rate_pct']:5.1f}%  | "
            f"{str(r['episodes_to_threshold']):<22} | {r['train_time_sec_mean']:6.1f}s"
        )
    print("=========================================================================\n")

    # Figura 1: Q-Learning + DQN + Double DQN + Baseline en el mismo plot
    plt.figure(figsize=(9, 5))
    colors = {
        "Q-Learning": "#2ca02c",
        "DQN": "#1f77b4",
        "Double DQN": "#ff7f0e",
    }

    for label, curves in curves_by_algo.items():
        min_len = min(len(c) for c in curves)
        arr = np.array([c[:min_len] for c in curves], dtype=np.float32)

        if min_len >= window:
            smoothed = np.array(
                [np.convolve(row, np.ones(window) / window, mode="valid") for row in arr]
            )
            x = np.arange(window, min_len + 1)
        else:
            smoothed = arr
            x = np.arange(1, min_len + 1)

        mean_curve = smoothed.mean(axis=0)
        std_curve = smoothed.std(axis=0)

        plt.plot(x, mean_curve, label=f"{label} (n={len(seeds)} semillas)", color=colors[label], linewidth=2)
        plt.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, color=colors[label], alpha=0.2)

    plt.axhline(
        rand_mean,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Baseline aleatorio (media={rand_mean:.2f}, {num_eval_eps} ep)",
    )
    plt.axhline(
        threshold,
        color="gray",
        linestyle=":",
        linewidth=1.2,
        label=f"Umbral eficiencia ({threshold:.0f})",
    )

    plt.xlabel("Episodio de entrenamiento")
    plt.ylabel(f"Retorno por episodio (media móvil {window} ep)")
    plt.title(f"Curvas de aprendizaje en Task2: Q-Learning vs. DQN vs. Double DQN (n={len(seeds)} semillas)")
    plt.legend(loc="best")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plot_out = "results/plots/learning_curves_comparison.png"
    plt.savefig(plot_out, dpi=180)
    plt.close()

    print(f"[OK] Tabla guardada en:   {csv_out} y {json_out}")
    print(f"[OK] Figura 1 guardada en: {plot_out}")


if __name__ == "__main__":
    main()
