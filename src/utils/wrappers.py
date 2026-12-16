import numpy as np
import gymnasium as gym


class Task2RewardWrapper(gym.Wrapper):
    """FrameSkip=4 + Features explícitas (facing + vector al objetivo) + Reward shaping limpio."""

    def __init__(self, env, skip: int = 4):
        super().__init__(env)
        self.skip = skip
        self.prev_phase = None
        self.prev_dist = None
        self.prev_px = None
        self.prev_chests = None
        self.prev_keys = None

    def _find_tile_in_grid(self, grid, code):
        ys, xs = np.where(grid == code)
        if len(xs) > 0:
            return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float32)
        return None

    def _get_player_pos(self, obs, info):
        px = info.get("agent", {}).get("position_px")
        if px is not None:
            return np.array([float(px[0]) / 16.0, float(px[1]) / 16.0], dtype=np.float32)
        return np.asarray(obs.get("player_tile", [0, 0]), dtype=np.float32)

    def _get_active_monster_pos(self, obs, p_pos):
        m_mask = np.asarray(obs.get("monsters_active_mask", []), dtype=np.float32).ravel()
        active_indices = np.where(m_mask > 0.5)[0]
        if len(active_indices) == 0:
            return None

        m_px = np.asarray(obs.get("monsters_position_px", []), dtype=np.float32)
        if m_px.ndim == 1 and m_px.size >= 2:
            m_px = m_px.reshape(-1, 2)

        if m_px.ndim == 2 and len(m_px) > 0:
            valid = [m_px[i] / 16.0 for i in active_indices if i < len(m_px)]
            if valid:
                return min(valid, key=lambda pos: float(np.abs(p_pos - pos).sum()))

        m_tiles = np.asarray(obs.get("monsters_tile", []), dtype=np.float32)
        if m_tiles.ndim == 1 and m_tiles.size >= 2:
            m_tiles = m_tiles.reshape(-1, 2)
        if m_tiles.ndim == 2 and len(m_tiles) > 0:
            valid = [m_tiles[i] for i in active_indices if i < len(m_tiles)]
            if valid:
                return min(valid, key=lambda pos: float(np.abs(p_pos - pos).sum()))

        return None

    def _get_phase_and_target(self, obs, info):
        p_pos = self._get_player_pos(obs, info)
        grid = np.asarray(obs.get("grid", []))
        entities = info.get("entities", {})

        # Fase 1: eliminar monstruo vivo
        m_pos = self._get_active_monster_pos(obs, p_pos)
        if m_pos is not None:
            return "monster", m_pos, m_pos

        # Fase 2: abrir cofre (código 4 en el grid)
        if entities.get("chests_remaining", 0) > 0:
            chest_pos = self._find_tile_in_grid(grid, 4) if grid.size > 0 else None
            if chest_pos is None:
                chest_pos = np.array([1.0, 3.0], dtype=np.float32)
            return "chest", chest_pos, None

        # Fase 3: cruzar la salida (código 5 en el grid)
        exit_pos = self._find_tile_in_grid(grid, 5) if grid.size > 0 else None
        if exit_pos is None:
            exit_pos = np.array([0.0, 3.5], dtype=np.float32)
        return "exit", exit_pos, None

    def _augment_obs(self, obs, info):
        p_pos = self._get_player_pos(obs, info)
        phase, target_pos, m_pos = self._get_phase_and_target(obs, info)

        facing = str(info.get("agent", {}).get("facing") or "").lower()
        facing_oh = [
            1.0 if facing == "up" else 0.0,
            1.0 if facing == "down" else 0.0,
            1.0 if facing == "left" else 0.0,
            1.0 if facing == "right" else 0.0,
        ]

        rel_goal = np.clip((target_pos - p_pos) / 10.0, -1.0, 1.0)
        phase_oh = [
            1.0 if phase == "monster" else 0.0,
            1.0 if phase == "chest" else 0.0,
            1.0 if phase == "exit" else 0.0,
        ]

        if m_pos is not None:
            rel_m = np.clip((m_pos - p_pos) / 10.0, -1.0, 1.0)
            m_dist = float(np.abs(m_pos - p_pos).sum())
            in_range = 1.0 if m_dist <= 1.6 else 0.0
            dx, dy = float(m_pos[0] - p_pos[0]), float(m_pos[1] - p_pos[1])
            if abs(dx) >= abs(dy):
                facing_m = 1.0 if ((dx < 0 and facing == "left") or (dx > 0 and facing == "right")) else 0.0
            else:
                facing_m = 1.0 if ((dy < 0 and facing == "up") or (dy > 0 and facing == "down")) else 0.0
        else:
            rel_m = np.zeros(2, dtype=np.float32)
            in_range = 0.0
            facing_m = 0.0

        has_key = 1.0 if info.get("inventory", {}).get("keys", 0) > 0 else 0.0
        chests_left = 1.0 if info.get("entities", {}).get("chests_remaining", 0) > 0 else 0.0
        near_top_traps = 1.0 if p_pos[1] <= 1.5 else 0.0
        near_bot_traps = 1.0 if p_pos[1] >= 5.5 else 0.0

        extra = np.array(
            facing_oh
            + [float(rel_goal[0]), float(rel_goal[1])]
            + phase_oh
            + [float(rel_m[0]), float(rel_m[1]), in_range, facing_m, has_key, chests_left, near_top_traps, near_bot_traps],
            dtype=np.float32,
        )

        aug_obs = dict(obs)
        aug_obs["extra_features"] = extra
        dist = float(np.abs(target_pos - p_pos).sum())
        return aug_obs, phase, dist, (in_range > 0.5 and facing_m > 0.5)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        aug_obs, phase, dist, _ = self._augment_obs(obs, info)
        self.prev_phase = phase
        self.prev_dist = dist
        px = info.get("agent", {}).get("position_px")
        self.prev_px = tuple(px) if px is not None else None
        self.prev_chests = info.get("entities", {}).get("chests_remaining", 0)
        self.prev_keys = info.get("inventory", {}).get("keys", 0)
        return aug_obs, info

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        obs = None
        did_damage = False

        for _ in range(self.skip):
            obs, _raw_reward, terminated, truncated, info = self.env.step(action)
            signals = info.get("reward", {}).get("reward_signals", {})
            entities = info.get("entities", {})
            inventory = info.get("inventory", {})

            step_r = -0.02

            # 1. Combate real
            prev_m_hp = signals.get("prev_monster_hp_total", 0)
            curr_m_hp = signals.get("monster_hp_total", 0)
            if curr_m_hp < prev_m_hp:
                did_damage = True
                step_r += 5.0 * (prev_m_hp - curr_m_hp)

            step_r += 15.0 * signals.get("monster_kill", 0)

            # 2. Cofre, llave y salida
            curr_chests = entities.get("chests_remaining", 0)
            if self.prev_chests is not None and curr_chests < self.prev_chests:
                step_r += 15.0 * (self.prev_chests - curr_chests)
            self.prev_chests = curr_chests

            curr_keys = inventory.get("keys", 0)
            if self.prev_keys is not None and curr_keys > self.prev_keys:
                step_r += 10.0 * (curr_keys - self.prev_keys)
            self.prev_keys = curr_keys

            step_r += 15.0 * signals.get("door_opened", 0)
            if signals.get("exit_reached", 0) or signals.get("world_completed", 0):
                step_r += 40.0

            # 3. Daño recibido, pinchos y muerte
            step_r -= 2.0 * signals.get("hp_loss", 0)
            step_r -= 2.0 * signals.get("trap_triggered", 0)
            step_r -= 15.0 * signals.get("death", 0)

            total_reward += step_r
            if terminated or truncated:
                break

        aug_obs, curr_phase, curr_dist, ready_to_strike = self._augment_obs(obs, info)

        px = info.get("agent", {}).get("position_px")
        end_px = tuple(px) if px is not None else None
        moved = (self.prev_px is not None and end_px is not None and end_px != self.prev_px)
        self.prev_px = end_px

        # 4. Progreso continuo hacia el objetivo activo (solo si Link se movió)
        if curr_phase == self.prev_phase and self.prev_dist is not None:
            if moved:
                total_reward += 1.5 * (self.prev_dist - curr_dist)
            elif not did_damage:
                total_reward -= 0.10

        # 5. Pequeño empujón para descubrir la espada cuando está encarado y a rango del monstruo
        if curr_phase == "monster" and ready_to_strike and action == 5:
            total_reward += 0.25

        self.prev_phase = curr_phase
        self.prev_dist = curr_dist

        return aug_obs, float(total_reward), terminated, truncated, info
