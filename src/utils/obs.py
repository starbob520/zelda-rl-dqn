import numpy as np


def flatten_obs(obs: dict) -> np.ndarray:
    """Aplana y normaliza el diccionario de observación ('full') a un vector 1D float32."""
    parts = [
        obs["grid"].astype(np.float32).ravel() / 10.0,
        obs["player_position_px"].astype(np.float32).ravel() / 160.0,
        obs["player_tile"].astype(np.float32).ravel() / 10.0,
        obs["health"].astype(np.float32).ravel() / 10.0,
        obs["gold"].astype(np.float32).ravel() / 10.0,
        obs["keys"].astype(np.float32).ravel(),
        obs["inventory_ids"].astype(np.float32).ravel() / 10.0,
        obs["monsters_position_px"].astype(np.float32).ravel() / 160.0,
        obs["monsters_tile"].astype(np.float32).ravel() / 10.0,
        obs["monsters_active_mask"].astype(np.float32).ravel(),
        obs["monsters_hp"].astype(np.float32).ravel() / 10.0,
    ]
    if "extra_features" in obs:
        parts.append(np.asarray(obs["extra_features"], dtype=np.float32).ravel())
    return np.concatenate(parts, axis=0)
