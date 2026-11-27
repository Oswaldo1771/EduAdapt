import numpy as np
import gymnasium as gym
from gymnasium import spaces

class TutorEstudiantesEnv(gym.Env):
    """Entorno de tutoría adaptativa para un estudiante simulado."""

    def __init__(self, max_pasos: int = 30):
        super().__init__()

        self.max_pasos = max_pasos

        # 1. Espacios de acción y observación
        # Acciones: 0 = fácil, 1 = medio, 2 = difícil
        self.action_space = spaces.Discrete(3)
        # Estados: 0 = inicio, 1..3 = bajo+(fácil,medio,difícil),
        #          4..6 = medio+(...), 7..9 = alto+(...)
        self.observation_space = spaces.Discrete(10)

        # 2. Matriz de probabilidad de acierto: filas = nivel (0:bajo, 1:medio, 2:alto),
        #    columnas = dificultad de la acción (0:fácil, 1:medio, 2:difícil)
        self.prob_acierto = np.array([
            [.70, .40, .20],  # Bajo
            [.80, .70, .40],  # Medio
            [.95, .80, .70],  # Alto
        ], dtype=np.float32)

        # Variables internas que se inicializan en reset()
        self.nivel = 0
        self.ultima_dificultad = None
        self.racha_aciertos_dificil = 0
        self.racha_fallos_dificil = 0
        self.paso_actual = 0

    def _codificar_estado(self) -> int:
        """Convierte (self.nivel, self.ultima_dificultad) en un entero de 0 a 9."""
        # Si self.ultima_dificultad es None (aún no hay ejercicio previo), devuelve 0.
        if self.ultima_dificultad is None:
            return 0
            
        # Si ya hay última dificultad (0, 1 o 2), calcula el índice según self.nivel (0, 1 o 2).
        dificultad = self.ultima_dificultad
        if self.nivel == 0:
            return dificultad + 1
        elif self.nivel == 1:
            return dificultad + 4
        else:
            return dificultad + 7

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Reinicia nivel del estudiante (ej. 0 = bajo), última dificultad, rachas y contador de pasos
        self.nivel = 0
        self.ultima_dificultad = None
        self.racha_aciertos_dificil = 0
        self.racha_fallos_dificil = 0
        self.paso_actual = 0

        obs = self._codificar_estado()
        info = {"nivel": self.nivel, "paso": self.paso_actual}
        return obs, info

    def step(self, action: int):
        action = int(action)
        assert self.action_space.contains(action), f"Acción inválida: {action}"

        reward = 0.0
        nivel_anterior = self.nivel

        # 1. Determinar si el estudiante acierta usando self.prob_acierto y self.np_random
        prob = self.prob_acierto[nivel_anterior, action]
        acerto = bool(self.np_random.random() < prob)

        # 2. Recompensa por acierto (+1) y frustración (-2 si nivel bajo y acción difícil)
        if acerto:
            reward += 1
        if self.nivel == 0 and action == 2:
            reward -= 2

        # 3. Actualizar rachas solo cuando la acción es difícil (2) y subir/bajar nivel si llega a 2
        #    Recuerda reiniciar rachas al cambiar de nivel o si no se cumple la racha en difícil.
        if action == 2:
            if acerto:
                self.racha_aciertos_dificil += 1
                self.racha_fallos_dificil = 0
                if self.racha_aciertos_dificil == 2:
                    if self.nivel < 2:
                        self.nivel += 1
                        reward += 5  # +5 por subir de nivel
                    # Reinicia rachas tras evaluar el ascenso
                    self.racha_aciertos_dificil = 0
                    self.racha_fallos_dificil = 0
            else:
                self.racha_fallos_dificil += 1
                if self.nivel != 0: # Solo se reinicia la racha si no es de nivel 0
                    self.racha_aciertos_dificil = 0
                if self.racha_fallos_dificil == 2:
                    if self.nivel > 0:
                        self.nivel -= 1
                    # Reinicia rachas tras evaluar el descenso
                    self.racha_aciertos_dificil = 0
                    self.racha_fallos_dificil = 0
        else:
            # Reiniciar las rachas si el ejercicio no fue difícil
            if self.nivel != 0: # Solo se reinicia la racha si no es de nivel 0
                    self.racha_aciertos_dificil = 0
            self.racha_fallos_dificil = 0

        # 4. Actualizar última dificultad y avanzar contador de pasos
        self.ultima_dificultad = action
        self.paso_actual += 1

        # 5. Condiciones de fin de episodio
        terminated = False  # No hay condición terminal anticipada definida
        truncated = self.paso_actual >= self.max_pasos

        obs = self._codificar_estado()
        info = {
            "nivel": self.nivel,
            "nivel_anterior": nivel_anterior,
            "acerto": acerto,
            "paso": self.paso_actual,
        }

        return obs, reward, terminated, truncated, info