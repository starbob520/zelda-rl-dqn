# Aprendizaje por Refuerzo en NesyLink (Task2)

Proyecto de *Introducción a la Inteligencia Artificial* (Grado en Ciencia de Datos e Inteligencia Artificial, UMH). Implementación desde cero (sin Stable-Baselines3) de **Q-Learning tabular**, **DQN** y **Double DQN**, además de un **baseline aleatorio**, en el entorno `NesyLink-MathematicalLogic-Task2-v0` (7 acciones discretas).

## Qué se ha implementado
* **Baseline aleatorio:** agente de referencia que selecciona acciones al azar.
* **Q-Learning tabular:** tabla Q basada en diccionario con actualización TD directa, política `ε`-greedy y discretización de la observación (`discretize_obs`).
* **DQN y Double DQN:** implementación propia en PyTorch con `QNetwork`, `ReplayBuffer`, red objetivo y exploración `ε`-greedy.
* **Flujo de experimentos:** entrenamiento reproducible con varias semillas (`42, 67, 325`, 400 episodios), evaluación separada en modo voraz (`ε = 0`), barrido de hiperparámetros, exportación de trazas en JSON y visualización de partidas.

## Hardware utilizado
* Entrenamiento y evaluación ejecutados en **CPU** (MacBook Air Apple Silicon).
* Tiempo medio por ejecución (400 episodios): ~15 segundos (Q-Learning tabular) y ~41 segundos (DQN y Double DQN).

## Instalación
```bash
python -m venv nesylink_env
source nesylink_env/bin/activate
pip install -r requirements.txt
```

## Estructura del proyecto
* `configs/task2.yaml`: configuración reproducible de semillas, hiperparámetros (Q-Learning, DQN y Double DQN), evaluación y barrido.
* `src/agents/q_learning.py`: implementación de `QLearningAgent` (tabla Q con diccionario).
* `src/agents/dqn.py`: implementación en PyTorch de `QNetwork`, `ReplayBuffer` y `DQNAgent` (DQN y Double DQN).
* `src/utils/obs.py`: vectorización y normalización con `extra_features` (`flatten_obs`) y discretización del estado para Q-Learning (`discretize_obs`).
* `src/utils/wrappers.py`: moldeado de recompensa (`Task2RewardWrapper`).
* `src/utils/diagnostics.py`: exportación de trazas paso a paso y valores Q en JSON.
* `scripts/`: entrenamiento (`train_qlearning.py`, `train_dqn.py`), evaluación (`evaluate.py`), barrido de hiperparámetros (`sweep.py`), baseline aleatorio (`run_random.py`) y visualización (`watch_agent.py`).
* `tests/`: prueba de diagnósticos JSON (`test_diagnostics.py`).
* `results/`: logs en crudo (`.csv`, `.json`), modelos guardados (`.pkl`, `.pt`) y gráficas generadas (`.png`).

## Cómo reproducir los experimentos

1. **Entrenar Q-Learning tabular (3 semillas: 42, 67, 325):**
   ```bash
   python scripts/train_qlearning.py
   ```
2. **Entrenar DQN y Double DQN (3 semillas: 42, 67, 325):**
   ```bash
   python scripts/train_dqn.py
   ```
3. **Evaluación separada en modo voraz (`ε = 0`):**
   ```bash
   python scripts/evaluate.py
   ```
   *(Genera `results/logs/eval_summary.csv`, `results/logs/eval_summary.json` y `results/plots/learning_curves_comparison.png`.)*
4. **Barrido de hiperparámetros (2 hiperparámetros × 5 valores):**
   ```bash
   python scripts/sweep.py
   ```
5. **Baseline aleatorio y diagnóstico JSON:**
   ```bash
   python scripts/run_random.py
   python tests/test_diagnostics.py
   ```
6. **Visualizar un agente entrenado:**
   ```bash
   python scripts/watch_agent.py --mode trained --model results/models/double_dqn_seed42.pt --delay 0.35
   ```
