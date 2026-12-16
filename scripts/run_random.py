import yaml
import numpy as np
import gymnasium as gym
import nesylink


def main():
    # Cargar configuración
    with open("configs/task2.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # Registrar entornos de NesyLink y crear Task2
    nesylink.register_gym_envs()
    env = gym.make(cfg["env_id"])

    num_episodes = cfg["baseline"]["num_episodes"]
    base_seed = cfg["seed"]

    rewards = []
    steps_list = []

    for ep in range(num_episodes):
        obs, info = env.reset(seed=base_seed + ep)
        done = False
        ep_reward = 0.0
        ep_steps = 0

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_steps += 1
            done = terminated or truncated

        rewards.append(ep_reward)
        steps_list.append(ep_steps)

    env.close()

    print(f"=== Baseline Aleatorio en {cfg['env_id']} ({num_episodes} episodios) ===")
    print(f"Recompensa media: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"Recompensa min / max: {np.min(rewards):.2f} / {np.max(rewards):.2f}")
    print(f"Pasos medios por episodio: {np.mean(steps_list):.1f}")
    print(f"Último info del entorno: {info}")


if __name__ == "__main__":
    main()
