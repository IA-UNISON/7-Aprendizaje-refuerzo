"""
El problema del jugador pero como un problema de aprendizaje por refuerzo

"""

from RL import MDPsim, SARSA, Q_learning, PoliticaGreedy
from random import random, randint

class Jugador(MDPsim):
    """
    Clase que representa un MDP para el problema del jugador.
    
    El jugador tiene un capital inicial y el objetivo es llegar a un capital
    objetivo o quedarse sin dinero.
    
    """
    def __init__(self, meta, ph, gama):
        self.estados = tuple(range(meta + 1))
        self.meta = meta
        self.ph = ph
        self.gama = gama
        
    def estado_inicial(self):
        return randint(1, self.meta - 1)
    
    def acciones_legales(self, s):
        if s == 0 or s == self.meta:
            return []
        return [i for i in range(1, min(s, self.meta - s) + 1)]
    
    def recompensa(self, s, a, s_):
        return self.meta if s_ == self.meta else 0
    
    def transicion(self, s, a):
        return s + a if random() < self.ph else s - a
    
    def es_terminal(self, s):
        return s == 0 or s == self.meta
    
mdl = Jugador(meta=100, ph=0.5, gama=0.5)

Q_sarsa = SARSA( mdl, alfa=0.6, epsilon=0.05, n_ep=10_000, n_iter=100)
pi_s = PoliticaGreedy(Q_sarsa)

Q_ql = Q_learning( mdl, alfa=0.6, epsilon=0.05, n_ep=10_000, n_iter=100)
pi_q = PoliticaGreedy(Q_ql)

print("Estado".center(10) + '|' +  "SARSA".center(10) + '|' + "Q-learning".center(10))
print("-"*10 + '|' + "-"*10 + '|' + "-"*10)
for s in mdl.estados:
    if not mdl.es_terminal(s):
        print(str(s).center(10) + '|' 
              + str(pi_s(s)).center(10) + '|' 
              + str(pi_q(s)).center(10))
print("-"*10 + '|' + "-"*10 + '|' + "-"*10)

""" 
***************************************************************************************
Responde las siguientes preguntas:
***************************************************************************************
1. ¿Qué pasa si se modifica el valor de epsilón de la política epsilon-greedy?
    Cuando hay un paso muy grande de exploración (epsilon alto), el agente explora más el espacio de estados,
    lo que puede llevar a una mejor política a largo plazo, pero también puede hacer que la convergencia sea más lenta.
    Por otro lado, un epsilon bajo favorece la explotación de las acciones conocidas, lo que puede acelerar la convergencia
    pero también puede llevar a quedar atrapado en óptimos locales.

2. ¿Para que sirve usar una politica epsilon-greedy?
    La política epsilon-greedy sirve para balancear la exploración y explotación en el aprendizaje por refuerzo.
    Con una probabilidad de epsilon, el agente selecciona una acción aleatoria (exploración), mientras que con
    una probabilidad de 1-epsilon, selecciona la acción con el valor Q más alto (explotación). Esto permite al
    agente descubrir nuevas estrategias mientras sigue aprovechando las acciones que ya conoce como buenas.
    
3. ¿Qué pasa con la política óptima y porqué si p_h es mayor a 0.5?
    Si p_h es mayor a 0.5, significa que el jugador tiene una mayor probabilidad de ganar en cada apuesta.
    En este caso, la política óptima tiende a ser más agresiva, apostando cantidades mayores para maximizar
    las ganancias.

4. ¿Y si es 0.5?
    Si p_h es igual a 0.5, significa que el jugador tiene una probabilidad igual de ganar o perder en cada apuesta.
    En este caso, la política óptima será más equilibrada, apostando cantidades moderadas para minimizar el riesgo
    de quedarse sin dinero rápidamente.

5. ¿Y si es menor a 0.5?
    Por otro lado, si p_h es menor a 0.5, la política óptima será más conservadora, apostando
    cantidades menores para minimizar las pérdidas y evitar quedarse sin dinero rápidamente.

6. ¿Qué pasa si se modifica el valor de la tasa de aprendizaje?
    tomar una tasa de aprendizaje alta puede llevar a una convergencia más rápida pero también a una mayor inestabilidad,
    mientras que una tasa de aprendizaje baja puede hacer que la convergencia sea más lenta pero más estable.

7. ¿Qué pasa si se modifica el valor de gama?
    El valor de gama determina la importancia de las recompensas futuras en comparación con las recompensas inmediatas.
    Un valor de gama alto (cercano a 1) hace que el agente valore más las recompensas futuras, mientras que un valor
    de gama bajo (cercano a 0) hace que el agente se enfoque más en las recompensas inmediatas. Esto puede afectar
    la política óptima aprendida por el agente, ya que puede cambiar su comportamiento dependiendo de cómo valore
    las recompensas a largo plazo frente a las recompensas inmediatas.

***************************************************************************************

"""