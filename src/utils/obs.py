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

def discretize_obs(obs: dict) -> tuple:
    """Convierte el diccionario de observación en una tupla discreta y compacta para Q-Learning tabular."""
    player_tile = tuple(int(x) for x in np.asarray(obs["player_tile"]).ravel())
    keys = int(np.sum(np.asarray(obs["keys"])))
    gold = int(np.sum(np.asarray(obs["gold"])))
    inventory = tuple(int(x) for x in np.asarray(obs["inventory_ids"]).ravel())

    active_mask = np.asarray(obs["monsters_active_mask"]).ravel()
    active_flags = tuple(int(x > 0) for x in active_mask)

    # Dirección relativa y distancia discretizada al monstruo activo más cercano
    nearest_rel = (0, 0, 0)
    m_tiles = np.asarray(obs["monsters_tile"])
    if len(player_tile) >= 2 and m_tiles.size >= 2 and m_tiles.size % 2 == 0:
        m_tiles = m_tiles.reshape(-1, 2)
        px, py = player_tile[0], player_tile[1]
        best_dist = None
        for idx, is_alive in enumerate(active_flags):
            if is_alive and idx < len(m_tiles):
                mx, my = int(m_tiles[idx, 0]), int(m_tiles[idx, 1])
                dx, dy = mx - px, my - py
                dist = abs(dx) + abs(dy)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    sx = 1 if dx > 0 else (-1 if dx < 0 else 0)
                    sy = 1 if dy > 0 else (-1 if dy < 0 else 0)
                    dist_bucket = 0 if dist <= 1 else (1 if dist <= 3 else 2)
                    nearest_rel = (sx, sy, dist_bucket)

    return (player_tile, keys, gold, inventory, active_flags, nearest_rel)
