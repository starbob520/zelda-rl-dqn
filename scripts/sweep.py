import os
import sys
import csv
import copy
import json
import time
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gymnasium as gym
import nesylink

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.utils.wrappers import Task2RewardWrapper
from scripts.train_dqn import train_single_run
from scripts.evaluate import evaluate_policy


def main():
    with open("configs/task2.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sweep_cfg = cfg["sweep"]
    algo_name = sweep_cfg.get("algo", "double_dqn")
    seeds = sweep_cfg.get("seeds", [42, 67])
    eval_episodes = int(sweep_cfg.get("eval_episodes", 20))
    params_grid = sweep_cfg["params"]

    nesylink.register_gym_envs()
    eval_env = gym.make(cfg["env_id"], observation_mode=cfg["observation_mode"])
    eval_env = Task2RewardWrapper(eval_env)

    raw_rows = []
    summary_rows = []

    total_runs = sum(len(vals) for vals in params_grid.values()) * len(seeds)
    run_idx = 0
    t_global = time.perf_counter()

    print(
        f"Iniciando barrido de hiperparámetros para {algo_name.upper()} "
        f"({total_runs} ejecuciones totales, {len(seeds)} semillas por valor)..."
    )

    for param_name, values in params_grid.items():
        print(f"\n--- Barrido de '{param_name}' ({len(values)} valores) ---")
        for val in values:
            seed_eval_returns = []
            seed_eval_wins = []
            seed_train_last50 = []
            seed_times = []

            for seed in seeds:
                run_idx += 1
                cfg_run = copy.deepcopy(cfg)
                cfg_run["dqn"][param_name] = val

                res = train_single_run(
                    cfg_run,
                    algo_name=algo_name,
                    seed=seed,
                    save_artifacts=False,
                    verbose=False,
                )

                rets, wins, _ = evaluate_policy(
                    eval_env,
                    agent=res["agent"],
                    num_episodes=eval_episodes,
                    eval_seed_base=20000,
                )

                eval_mean = float(np.mean(rets))
                eval_std = float(np.std(rets))
                win_rate = float(np.mean(wins) * 100.0)
                train_last50 = float(np.mean(res["rewards"][-50:]))

                seed_eval_returns.append(eval_mean)
                seed_eval_wins.append(win_rate)
                seed_train_last50.append(train_last50)
                seed_times.append(res["train_time_sec"])

                raw_rows.append({
                    "algo": algo_name,
                    "param": param_name,
                    "value": val,
                    "seed": seed,
                    "eval_return_mean": round(eval_mean, 2),
                    "eval_return_std": round(eval_std, 2),
                    "eval_win_rate_pct": round(win_rate, 1),
                    "train_last50_mean": round(train_last50, 2),
                    "train_time_sec": round(res["train_time_sec"], 2),
                })

                print(
                    f"  [{run_idx:2d}/{total_runs}] {param_name}={val} | seed={seed} | "
                    f"Eval (eps=0): {eval_mean:6.2f} (Éxito: {win_rate:5.1f}%) | "
                    f"Últimos 50 ep: {train_last50:6.2f} | {res['train_time_sec']:.1f}s"
                )

            summary_rows.append({
                "algo": algo_name,
                "param": param_name,
                "value": val,
                "seeds": len(seeds),
                "eval_return_mean": round(float(np.mean(seed_eval_returns)), 2),
                "eval_return_std": round(float(np.std(seed_eval_returns)), 2),
                "eval_win_rate_mean_pct": round(float(np.mean(seed_eval_wins)), 1),
                "train_last50_mean": round(float(np.mean(seed_train_last50)), 2),
                "train_last50_std": round(float(np.std(seed_train_last50)), 2),
                "train_time_sec_mean": round(float(np.mean(seed_times)), 1),
            })

    eval_env.close()
    total_elapsed = time.perf_counter() - t_global

    # Guardar CSVs y JSON en crudo
    os.makedirs("results/logs", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    raw_csv = "results/logs/sweep_raw.csv"
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_csv = "results/logs/sweep_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    summary_json = "results/logs/sweep_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "algo": algo_name,
                "seeds": seeds,
                "eval_episodes": eval_episodes,
                "total_time_sec": round(total_elapsed, 1),
                "summary": summary_rows,
            },
            f,
            indent=2,
        )

    # Imprimir tabla resumen del barrido
    print("\n================ RESUMEN DEL BARRIDO DE HIPERPARÁMETROS ================")
    print(f"{'Parámetro':<20} | {'Valor':<8} | {'Eval (media ± std)':<20} | {'Éxito (%)':<10} | {'Train últ.50'}")
    print("-" * 82)
    for row in summary_rows:
        eval_str = f"{row['eval_return_mean']:6.2f} ± {row['eval_return_std']:5.2f}"
        print(
            f"{row['param']:<20} | {str(row['value']):<8} | {eval_str:<20} | "
            f"{row['eval_win_rate_mean_pct']:6.1f}%   | {row['train_last50_mean']:6.2f}"
        )
    print(f"Tiempo total del barrido: {total_elapsed / 60.0:.1f} min")
    print("========================================================================\n")

    # Figura 2 obligatoria: Curva del retorno final por cada hiperparámetro
    param_names = list(params_grid.keys())
    fig, axes = plt.subplots(1, len(param_names), figsize=(6 * len(param_names), 4.8), sharey=True)
    if len(param_names) == 1:
        axes = [axes]

    pretty_names = {
        "lr": "Tasa de aprendizaje (lr)",
        "target_update_freq": "Frecuencia actualización red objetivo (pasos)",
    }

    for ax, p_name in zip(axes, param_names):
        rows = [r for r in summary_rows if r["param"] == p_name]
        x_labels = [str(r["value"]) for r in rows]
        x_idx = np.arange(len(rows))
        y_eval = np.array([r["eval_return_mean"] for r in rows], dtype=np.float32)
        y_err = np.array([r["eval_return_std"] for r in rows], dtype=np.float32)
        y_train = np.array([r["train_last50_mean"] for r in rows], dtype=np.float32)
        win_rates = [r["eval_win_rate_mean_pct"] for r in rows]

        ax.errorbar(
            x_idx,
            y_eval,
            yerr=y_err,
            marker="o",
            linewidth=2,
            capsize=4,
            color="#1f77b4",
            label=f"Retorno evaluación ε=0 (n={len(seeds)} semillas)",
        )
        ax.plot(
            x_idx,
            y_train,
            marker="s",
            linestyle="--",
            linewidth=1.5,
            color="#ff7f0e",
            alpha=0.85,
            label="Retorno entrenamiento (últimos 50 ep)",
        )

        # Marcar el valor seleccionado por defecto en task2.yaml
        default_val = cfg["dqn"].get(p_name)
        if default_val in [r["value"] for r in rows]:
            def_idx = [r["value"] for r in rows].index(default_val)
            ax.axvline(def_idx, color="green", linestyle=":", linewidth=1.4, label=f"Valor base ({default_val})")

        for xi, yi, wr in zip(x_idx, y_eval, win_rates):
            ax.annotate(
                f"{wr:.0f}%",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
                color="#1f77b4",
            )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel(pretty_names.get(p_name, p_name))
        ax.set_title(f"Barrido de {p_name} ({algo_name.upper()})")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    axes[0].set_ylabel("Retorno medio por episodio")
    fig.suptitle(
        f"Barrido de hiperparámetros en Task2 ({algo_name.upper()}, n={len(seeds)} semillas) — % = tasa de éxito",
        fontsize=11,
    )
    plt.tight_layout()

    plot_out = "results/plots/hyperparameter_sweep.png"
    plt.savefig(plot_out, dpi=180)
    plt.close()

    print(f"[OK] Resultados crudos: {raw_csv}")
    print(f"[OK] Resumen barrido:   {summary_csv} y {summary_json}")
    print(f"[OK] Figura 2 guardada: {plot_out}")


if __name__ == "__main__":
    main()
