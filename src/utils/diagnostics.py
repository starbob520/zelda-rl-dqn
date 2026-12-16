import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from src.utils.obs import flatten_obs

ACTION_NAMES = {
    0: "NOOP",
    1: "UP",
    2: "DOWN",
    3: "LEFT",
    4: "RIGHT",
    5: "SWORD",
    6: "SHIELD",
}


def _to_json_safe(obj):
    """Convierte tipos de NumPy/PyTorch a tipos nativos serializables en JSON."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), 4)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return round(obj, 4)
    return obj


def export_episode_trace(
    env,
    agent=None,
    output_path: str = "results/logs/episode_trace.json",
    seed: int = 42,
    max_steps: int = 300,
    eval_mode: bool = True,
) -> dict:
    """
    Ejecuta un episodio completo y guarda un JSON detallado con:
      - Resumen global (recompensa, distribución de acciones, oscilaciones, eventos)
      - Traza paso a paso (posición, orientación, Q-values, recompensa, señales activas)
    Si agent=None, ejecuta acciones aleatorias (útil para probar el entorno sin modelo).
    """
    obs, info = env.reset(seed=seed)
    steps_log = []
    action_counter = Counter()

    total_reward = 0.0
    stuck_steps = 0
    oscillation_steps = 0
    tile_history = []

    init_tile = info.get("agent", {}).get("tile")
    if init_tile is not None:
        tile_history.append(tuple(init_tile))

    terminated = False
    truncated = False

    for step_idx in range(1, max_steps + 1):
        state = flatten_obs(obs)
        q_values = None

        if agent is None:
            action = int(env.action_space.sample())
        else:
            with torch.no_grad():
                s_tensor = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
                q_tensor = agent.q_net(s_tensor).squeeze(0)
                q_values = [round(float(v), 4) for v in q_tensor.cpu().numpy()]
            action = int(agent.select_action(state, eval_mode=eval_mode))

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)

        action_name = ACTION_NAMES.get(action, f"ACT_{action}")
        action_counter[action_name] += 1

        agent_info = info.get("agent", {})
        entities_info = info.get("entities", {})
        inv_info = info.get("inventory", {})
        raw_signals = info.get("reward", {}).get("reward_signals", {})

        # Guardamos solo las señales distintas de 0 para que el JSON sea fácil de leer
        active_signals = {
            k: v for k, v in raw_signals.items()
            if isinstance(v, (int, float, np.number)) and v != 0
        }

        curr_tile = tuple(agent_info["tile"]) if agent_info.get("tile") is not None else None
        if curr_tile is not None:
            if len(tile_history) >= 1 and curr_tile == tile_history[-1]:
                stuck_steps += 1
            if len(tile_history) >= 2 and curr_tile == tile_history[-2] and curr_tile != tile_history[-1]:
                oscillation_steps += 1
            tile_history.append(curr_tile)

        step_entry = {
            "step": step_idx,
            "action": action,
            "action_name": action_name,
            "q_values": dict(zip([ACTION_NAMES.get(i, str(i)) for i in range(len(q_values))], q_values))
            if q_values is not None
            else None,
            "reward": round(float(reward), 4),
            "cumulative_reward": round(total_reward, 4),
            "player_tile": list(curr_tile) if curr_tile is not None else None,
            "player_px": agent_info.get("position_px"),
            "facing": agent_info.get("facing"),
            "hp": agent_info.get("hp"),
            "keys": inv_info.get("keys"),
            "monsters_remaining": entities_info.get("monsters_remaining"),
            "chests_remaining": entities_info.get("chests_remaining"),
            "active_signals": active_signals,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
        steps_log.append(step_entry)

        if terminated or truncated:
            break

    game_info = info.get("game", {})
    trace = {
        "summary": {
            "mode": "random" if agent is None else "dqn_agent",
            "seed": seed,
            "total_steps": len(steps_log),
            "total_reward": round(total_reward, 4),
            "won": bool(game_info.get("world_completed") or game_info.get("exit_reached")),
            "dead": bool(game_info.get("dead", False)),
            "terminal_reason": info.get("terminal_reason"),
            "final_hp": info.get("agent", {}).get("hp"),
            "monsters_remaining": info.get("entities", {}).get("monsters_remaining"),
            "chests_remaining": info.get("entities", {}).get("chests_remaining"),
            "keys_collected": info.get("inventory", {}).get("keys"),
            "unique_tiles_visited": len(set(tile_history)),
            "stuck_steps": stuck_steps,
            "oscillation_steps": oscillation_steps,
            "action_distribution": dict(action_counter),
        },
        "steps": steps_log,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(_to_json_safe(trace), f, indent=2, ensure_ascii=False)

    return trace
