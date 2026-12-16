import os
import sys
import argparse
import yaml
import torch
import matplotlib.pyplot as plt
import gymnasium as gym
import nesylink

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.obs import flatten_obs
from src.utils.wrappers import Task2RewardWrapper
from src.agents.dqn import DQNAgent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["untrained", "trained"], required=True)
    parser.add_argument("--model", type=str, default=None, help="Ruta al archivo .pt")
    parser.add_argument("--delay", type=float, default=0.02, help="Pausa entre fotogramas (segundos)")
    args = parser.parse_args()

    with open("configs/task2.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["seed"]
    dqn_cfg = cfg["dqn"]
    algo_name = "double_dqn" if dqn_cfg.get("double_dqn", False) else "dqn"

    nesylink.register_gym_envs()
    env = gym.make(
        cfg["env_id"],
        observation_mode=cfg["observation_mode"],
        render_mode="rgb_array",
    )

    env = Task2RewardWrapper(env)

    obs, info = env.reset(seed=seed)
    state = flatten_obs(obs)

    agent = DQNAgent(state.shape[0], env.action_space.n, dqn_cfg)

    if args.mode == "untrained":
        action = env.action_space.sample()
    else:
        # 5% de ruido en evaluación evita bloqueos deterministas en estados idénticos
        if torch.rand(1).item() < 0.05:
            action = env.action_space.sample()
        else:
            action = agent.select_action(state, eval_mode=True)


    if args.mode == "trained":
        model_path = args.model or f"results/models/{algo_name}_seed{seed}.pt"
        if not os.path.exists(model_path):
            print(f"No existe el modelo '{model_path}'. Ejecuta primero: python scripts/train_dqn.py")
            env.close()
            return
        agent.q_net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        agent.q_net.eval()
        title = f"Entrenado ({algo_name.upper()})"
        print(f"Viendo agente ENTRENADO ({model_path})...")
    else:
        title = "Sin entrenar (Aleatorio)"
        print("Viendo agente SIN ENTRENAR (acciones aleatorias)...")

    # Configurar ventana en directo con matplotlib
    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 5))
    frame = env.render()
    im = ax.imshow(frame)
    ax.axis("off")
    ax.set_title(title)
    plt.show(block=False)

    done = False
    total_reward = 0.0
    steps = 0

    while not done:
        if not plt.fignum_exists(fig.number):
            print("Ventana cerrada manualmente.")
            break

        if args.mode == "untrained":
            action = env.action_space.sample()
        else:
            action = agent.select_action(state, eval_mode=True)

        obs, reward, terminated, truncated, info = env.step(action)
        state = flatten_obs(obs)
        total_reward += reward
        steps += 1
        done = terminated or truncated

        frame = env.render()
        im.set_data(frame)
        ax.set_title(f"{title} | Paso: {steps} | Recompensa: {total_reward:.1f}")
        plt.pause(args.delay)

    plt.ioff()
    plt.close(fig)
    env.close()
    won = info.get("game", {}).get("world_completed", False)
    print(f"Fin del episodio | Pasos: {steps} | Recompensa: {total_reward:.2f} | Ganó: {won}")


if __name__ == "__main__":
    main()
