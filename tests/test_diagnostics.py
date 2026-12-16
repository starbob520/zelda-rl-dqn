import json
from pathlib import Path
import yaml
import torch
import gymnasium as gym
import nesylink

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from src.agents.dqn import DQNAgent
from src.utils.obs import flatten_obs
from src.utils.wrappers import Task2RewardWrapper
from src.utils.diagnostics import export_episode_trace


def _load_env_and_cfg():
    nesylink.register_gym_envs()
    with open("configs/task2.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env = gym.make(cfg["env_id"], observation_mode=cfg["observation_mode"])
    env = Task2RewardWrapper(env)
    return env, cfg


def _try_load_trained_agent(env, cfg):
    obs, _ = env.reset(seed=cfg["seed"])
    obs_dim = int(flatten_obs(obs).shape[0])
    assert isinstance(env.action_space, gym.spaces.Discrete)
    n_actions = int(env.action_space.n)

    seed = cfg["seed"]
    is_double = cfg["dqn"].get("double_dqn", False)
    candidates = [
        Path(f"results/models/{'double_dqn' if is_double else 'dqn'}_seed{seed}.pt"),
        Path(f"results/models/dqn_seed{seed}.pt"),
        Path(f"results/models/double_dqn_seed{seed}.pt"),
    ]

    for model_path in candidates:
        if model_path.exists():
            checkpoint = torch.load(model_path, map_location="cpu")
            if isinstance(checkpoint, dict) and "q_net" in checkpoint:
                raw_cfg = checkpoint.get("cfg", cfg["dqn"])
                agent_cfg = raw_cfg["dqn"] if isinstance(raw_cfg, dict) and "dqn" in raw_cfg else raw_cfg
                ckpt_obs_dim = int(checkpoint.get("obs_dim", obs_dim))
                ckpt_n_actions = int(checkpoint.get("n_actions", n_actions))
                agent = DQNAgent(ckpt_obs_dim, ckpt_n_actions, agent_cfg)
                agent.q_net.load_state_dict(checkpoint["q_net"])
            elif isinstance(checkpoint, dict) and "q_net_state_dict" in checkpoint:
                agent = DQNAgent(obs_dim, n_actions, cfg["dqn"])
                agent.q_net.load_state_dict(checkpoint["q_net_state_dict"])
            elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                agent = DQNAgent(obs_dim, n_actions, cfg["dqn"])
                agent.q_net.load_state_dict(checkpoint["model_state_dict"])
            else:
                agent = DQNAgent(obs_dim, n_actions, cfg["dqn"])
                agent.q_net.load_state_dict(checkpoint)

            agent.q_net.eval()
            print(f"[INFO] Modelo cargado: {model_path}")
            return agent

    print("[INFO] No se encontró modelo entrenado; se ejecutará diagnóstico con agente aleatorio.")
    return None


def test_export_episode_trace_json():
    env, cfg = _load_env_and_cfg()
    output_path = Path("results/logs/test_trace.json")

    agent = _try_load_trained_agent(env, cfg)
    trace = export_episode_trace(
        env=env,
        agent=agent,
        output_path=str(output_path),
        seed=cfg["seed"],
        max_steps=200,
        eval_mode=True,
    )
    env.close()

    assert output_path.exists(), "No se generó el archivo JSON."
    with output_path.open("r", encoding="utf-8") as f:
        loaded = json.load(f)

    assert "summary" in loaded and "steps" in loaded
    assert loaded["summary"]["total_steps"] > 0
    assert len(loaded["steps"]) == loaded["summary"]["total_steps"]

    summary = loaded["summary"]
    print("\n================ RESUMEN DEL DIAGNÓSTICO ================")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"JSON guardado en: {output_path.resolve()}")
    print("=========================================================\n")

    print("Últimos 5 pasos registrados:")
    for s in loaded["steps"][-5:]:
        print(
            f"  Paso {s['step']:3d} | Act: {s['action_name']:6s} | Tile: {s['player_tile']} "
            f"| Facing: {str(s['facing']):5s} | R: {s['reward']:+6.2f} "
            f"| Monstruos: {s['monsters_remaining']} | Llaves: {s['keys']} | Q: {s['q_values']}"
        )

    assert isinstance(trace["summary"]["total_reward"], (int, float))


if __name__ == "__main__":
    test_export_episode_trace_json()
    print("\n[OK] Test superado correctamente.")

