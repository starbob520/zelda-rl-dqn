# Aprendizaje por Refuerzo en NesyLink (Task2): DQN vs. Double DQN

Proyecto de *Introducción a la Inteligencia Artificial* (Grado en Ciencia de Datos e Inteligencia Artificial, UMH). Implementación desde cero en PyTorch (sin Stable-Baselines3) de **DQN** y **Double DQN** frente a un **baseline aleatorio** en `NesyLink-MathematicalLogic-Task2-v0`.

## Hardware utilizado
* Entrenamiento y evaluación ejecutados en **CPU** (MacBook Air Apple Silicon).
* Tiempo medio por ejecución (400 episodios): ~38 segundos.

## Instalación
```bash
python -m venv nesylink_env
source nesylink_env/bin/activate
pip install -r requirements.txt
```

## Estructura del proyecto
* `configs/task2.yaml`: configuración reproducible de semillas, entrenamiento, evaluación y barrido.
* `src/agents/dqn.py`: implementación propia de `QNetwork`, `ReplayBuffer` y `DQNAgent` (DQN y Double DQN).
* `src/utils/obs.py` y `src/utils/wrappers.py`: extracción de características (`extra_features`) y moldeado de recompensa (`Task2RewardWrapper`).
* `src/utils/diagnostics.py`: exportación de trazas paso a paso y valores Q en JSON.
* `scripts/`: entrenamiento, evaluación voraz (`ε = 0`), barrido de hiperparámetros, baseline aleatorio y visualización.
* `results/`: logs en crudo (`.csv`, `.json`), modelos entrenados (`.pt`) y figuras finales (`.png`).

## Cómo reproducir los experimentos

1. **Entrenar DQN y Double DQN (3 semillas: 42, 67, 325):**
   ```bash
   python scripts/train_dqn.py
   ```
2. **Evaluación separada en modo voraz (`ε = 0`), tabla final y Figura 1:**
   ```bash
   python scripts/evaluate.py
   ```
3. **Barrido de hiperparámetros (2 hiperparámetros × 5 valores) y Figura 2:**
   ```bash
   python scripts/sweep.py
   ```
4. **Baseline aleatorio y diagnóstico JSON:**
   ```bash
   python scripts/run_random.py
   python tests/test_diagnostics.py
   ```
5. **Visualizar un agente entrenado:**
   ```bash
   python scripts/watch_agent.py --mode trained --model results/models/double_dqn_seed42.pt --delay 0.35
   ```
