import numpy as np
import gymnasium as gym
from gymnasium import spaces


class EduAdaptTutorEnv(gym.Env):
    """
    Entorno de Gymnasium para el tutor adaptativo EduAdapt.
    Estados (9): nivel_estudiante (0=Bajo, 1=Medio, 2=Alto) x ultima_dificultad (0=Fácil, 1=Medio, 2=Difícil)
    Acciones (3): proponer ejercicio 0=Fácil, 1=Medio, 2=Difícil
    """

    metadata = {"render_modes": ["human"]}

    NIVELES = {0: "Bajo", 1: "Medio", 2: "Alto"}
    DIFICULTADES = {0: "Fácil", 1: "Medio", 2: "Difícil"}

    # Matriz [nivel, dificultad] -> probabilidad de acierto
    PROBS_ACIERTO = np.array([
        [0.85, 0.45, 0.15],  # Nivel Bajo
        [0.95, 0.78, 0.40],  # Nivel Medio
        [0.98, 0.90, 0.75],  # Nivel Alto
    ], dtype=np.float32)

    def __init__(self, max_steps: int = 20):
        super().__init__()
        self.max_steps = max_steps
        self.observation_space = spaces.Discrete(9)
        self.action_space = spaces.Discrete(3)

        self.nivel = 0
        self.ultima_dificultad = 0
        self.progreso = 0.0
        self.paso_actual = 0

    def _get_obs(self) -> int:
        return int(self.nivel * 3 + self.ultima_dificultad)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Inicia mayormente en nivel bajo o medio para evaluar la adaptación
        self.nivel = int(self.np_random.choice([0, 1], p=[0.7, 0.3]))
        self.ultima_dificultad = 0
        self.progreso = 0.0
        self.paso_actual = 0
        return self._get_obs(), {"nivel": self.nivel}

    def step(self, action: int):
        action = int(action)
        self.paso_actual += 1

        prob = self.PROBS_ACIERTO[self.nivel, action]
        acerto = bool(self.np_random.random() < prob)

        reward = 0.0
        subio_nivel = False

        # Recompensa por acierto (+1) y avance de dominio
        if acerto:
            reward += 1.0
            if action >= self.nivel:
                self.progreso += 1.0
            else:
                self.progreso += 0.25  # Ejercicio demasiado fácil genera poco aprendizaje

        # Penalización por frustración (-2): ejercicio difícil con nivel bajo
        if self.nivel == 0 and action == 2:
            reward -= 2.0
            self.progreso = max(0.0, self.progreso - 0.5)

        # Subida de nivel (+5) al consolidar dominio
        if self.progreso >= 2.0 and self.nivel < 2:
            self.nivel += 1
            self.progreso = 0.0
            reward += 5.0
            subio_nivel = True

        self.ultima_dificultad = action
        terminated = False
        truncated = self.paso_actual >= self.max_steps

        info = {
            "acerto": acerto,
            "nivel": self.nivel,
            "subio_nivel": subio_nivel,
        }
        return self._get_obs(), float(reward), terminated, truncated, info