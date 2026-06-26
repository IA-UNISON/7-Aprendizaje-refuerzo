"""
El problema del blackjack simplificado como un problema de aprendizaje por refuerzo

"""

from RL import MDPsim, SARSA, Q_learning, PoliticaGreedy
from random import random, choices

class BlackJack(MDPsim):
    """
    Clase que representa un MDP para el problema del jugador.
    
    El jugador tiene un capital inicial y el objetivo es llegar a un capital
    objetivo o quedarse sin dinero.
    
    """
    def __init__(self, gama):
        # Definir los parámetros del blackjack
        # Estados: (puntuación_jugador, carta_dealer, as_usable)
        # Puntuación: 12-21 (< 12 siempre debe hacer hit)
        self.estados = [(j, d, a) for j in range(12, 22) for d in range(1, 11) for a in [True, False]]
        # jugador: 12-21, d=dealer: 1-10, a=usable ace: True/False
        self.gama = gama
        self.terminal = False
        self.resultado = None
        # Mantener el estado actual y la mano del dealer para simular el juego
        self.mano_jugador = []
        self.mano_dealer = []
        self.es_blackjack_natural = False

    def _calcular_puntuacion(self, mano):
        """Calcula la puntuación de una mano y si hay un as usable."""
        puntuacion = 0
        ases = 0
        
        # Primera pasada: contar ases y sumar puntuaciones
        for carta in mano:
            if carta == 1:  # As
                ases += 1
                puntuacion += 11
            elif carta >= 10:  # J, Q, K (representados como 10)
                puntuacion += 10
            else:
                puntuacion += carta
        
        # Ajustar ases de 11 a 1 si es necesario para no pasarse de 21
        ases_como_once = ases  # Rastrear cuántos ases pueden valer 11
        while puntuacion > 21 and ases_como_once > 0:
            puntuacion -= 10  # Convertir un as de 11 a 1 (resta 10)
            ases_como_once -= 1
        
        # Un as es "usable" si se está contando como 11 (no como 1)
        as_usable = ases_como_once > 0
        
        return puntuacion, as_usable

    def _generar_carta(self):
        """Genera una carta aleatoria con distribución correcta.
        
        Probabilidad: 4/13 para valor 10 (4 figuras), 1/13 para valores 1-9.
        Esto simula una baraja estándar con valores únicos 1-10.
        """
        cartas = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        pesos = [1, 1, 1, 1, 1, 1, 1, 1, 1, 4]  # 4 cartas de valor 10 (J, Q, K, 10)
        return choices(cartas, weights=pesos, k=1)[0]

    def repartir_cartas(self):
        """Simula la repartición inicial de cartas."""
        self.mano_jugador = [self._generar_carta(), self._generar_carta()]
        self.mano_dealer = [self._generar_carta(), self._generar_carta()]
        
    def estado_inicial(self):
        """Implementar el estado inicial del blackjack."""
        self.es_blackjack_natural = False
        
        # Repartir cartas iniciales
        self.repartir_cartas()
        puntuacion_j, as_j = self._calcular_puntuacion(self.mano_jugador)
        carta_dealer = self.mano_dealer[0]
        
        # Verificar Blackjack natural (21 en las primeras 2 cartas)
        if puntuacion_j == 21 and len(self.mano_jugador) == 2:
            self.es_blackjack_natural = True
        
        # Si la puntuación es < 12, seguir pidiendo cartas hasta alcanzar 12+
        # (En blackjack, < 12 nunca se pasa de 21 con una carta más)
        while puntuacion_j < 12:
            nueva_carta = self._generar_carta()
            self.mano_jugador.append(nueva_carta)
            puntuacion_j, as_j = self._calcular_puntuacion(self.mano_jugador)
        
        return (puntuacion_j, carta_dealer, as_j)
        
    def acciones_legales(self, s):
        """Implementar las acciones legales del blackjack."""
        puntuacion, dealer, as_usable = s
        # Estados terminales no tienen acciones legales
        if puntuacion > 21:
            return []
        # Si la puntuación es >= 21, solo puede parar (stand)
        if puntuacion >= 21:
            return ["stand"]
        # Si la puntuación es < 21, puede tomar (hit) o parar (stand)
        return ["hit", "stand"]
    
    def recompensa(self, s, a, s_):
        """Implementar la recompensa del blackjack."""
        puntuacion_j, dealer_vis, _ = s
        puntuacion_j_new, dealer_new, _ = s_
        
        # Si busted (> 21), recompensa negativa
        if puntuacion_j_new > 21 and puntuacion_j_new != 22:
            return -1
        
        # Si es "stand" (estado con puntuación 22)
        if a == "stand":
            # Jugar la mano del dealer (dealer siempre toma hasta 17)
            mano_dealer_copy = self.mano_dealer.copy()
            while True:
                puntuacion_d, _ = self._calcular_puntuacion(mano_dealer_copy)
                if puntuacion_d >= 17:
                    break
                mano_dealer_copy.append(self._generar_carta())
            
            puntuacion_d, _ = self._calcular_puntuacion(mano_dealer_copy)
            
            # Si dealer busted
            if puntuacion_d > 21:
                return 1
            
            # Comparar puntuaciones
            if puntuacion_j > puntuacion_d:
                # Recompensa diferenciada para Blackjack natural
                return 1.5 if self.es_blackjack_natural else 1
            elif puntuacion_j < puntuacion_d:
                return -1
            else:
                return 0
        
        # Si aún no es terminal, recompensa neutra
        return 0
    
    def transicion(self, s, a):
        """Implementar el sucesor del blackjack """
        puntuacion, dealer, as_usable = s
        
        if a == "hit":
            # Tomar una carta
            nueva_carta = self._generar_carta()
            self.mano_jugador.append(nueva_carta)
            puntuacion_nueva, as_usable_nuevo = self._calcular_puntuacion(self.mano_jugador)
            # Clamping a rango válido [12, 21]
            puntuacion_nueva = max(12, min(21, puntuacion_nueva))
            return (puntuacion_nueva, dealer, as_usable_nuevo)
        
        elif a == "stand":
            # Parar: devolver puntuación 22 para marcar como terminal
            return (22, dealer, as_usable)

    
    def es_terminal(self, s):
        """Implementar la condición de estado terminal del blackjack."""
        puntuacion, dealer, as_usable = s
        # Un estado es terminal solo si el jugador se pasa de 21 (bust)
        return puntuacion > 21


if __name__ == "__main__":

    blackjack = BlackJack(gama=1.0)

    # Definir los parámetros de SARSA y Q-learning
    alfa = 0.1          # Tasa de aprendizaje
    epsilon = 0.7       # Probabilidad de exploración
    n_ep = 10000        # Número de episodios
    n_iter = 100        # Número máximo de iteraciones por episodio

    # Crear instancias de cada algoritmo
    Q_sarsa = SARSA(blackjack, epsilon=epsilon, alfa=alfa, n_ep=n_ep, n_iter=n_iter)
    Q_ql = Q_learning(blackjack, epsilon=epsilon, alfa=alfa, n_ep=n_ep, n_iter=n_iter)

    # Encuentra las políticas óptimas para cada algoritmo
    pi_s = PoliticaGreedy(Q_sarsa)
    pi_q = PoliticaGreedy(Q_ql)

    # Imprime las políticas óptimas para cada estado no terminal
    print("Estado".center(15) + '|' +  "SARSA".center(15) + '|' + "Q-learning".center(15))
    print("-"*15 + '|' + "-"*15 + '|' + "-"*15)
    for s in sorted(blackjack.estados):
        if not blackjack.es_terminal(s):
            accion_sarsa = pi_s(s) if pi_s(s) else "N/A"
            accion_ql = pi_q(s) if pi_q(s) else "N/A"
            print(str(s).center(15) + '|' 
                  + str(accion_sarsa).center(15) + '|' 
                  + str(accion_ql).center(15))
    print("-"*15 + '|' + "-"*15 + '|' + "-"*15)


"""
****************************************************************************************
Responde las siguientes preguntas:

1. ¿Cuáles son los estados, acciones, recompensas y transiciones en el problema del 
    blackjack?
    Los estados se representan como tuplas (puntuación del jugador, carta visible del dealer,
    as usable). Las acciones son "hit" (tomar otra carta) y "stand" (parar). Las recompensas 
    son -1 si el jugador se pasa de 21, 1 si gana, 0 si empata y -1 si pierde. Las transiciones
    dependen de la acción tomada y del resultado de la mano del dealer.

2. ¿Cómo se pueden representar los estados del blackjack de manera eficiente para el 
    aprendizaje por refuerzo?
    Los estados pueden representarse como tuplas (puntuación del jugador, carta visible del dealer,
    as usable). Para hacerlo eficiente, se pueden utilizar estructuras de datos como diccionarios
    o tablas hash para almacenar y acceder rápidamente a los valores de Q.

3. ¿Qué pasa si se modifica el valor de epsilón de la política epsilon-greedy?
    Si se incrementa el valor de epsilon, se aumenta la probabilidad de exploración,
    lo que puede llevar a una mejor exploración del espacio de estados pero también 
    a una convergencia más lenta. Si se disminuye el valor de epsilon, se favorece 
    la explotación de las acciones ya conocidas, lo que puede acelerar la convergencia
    pero también puede llevar a quedar atrapado en óptimos locales.

4. ¿Cómo afecta el valor de alfa en la convergencia de los algoritmos SARSA y Q-learning?
    El valor de alfa (tasa de aprendizaje) determina cuánto se actualizan los valores de Q
    en cada iteración. Un alfa alto puede llevar a una convergencia más rápida pero también
    a una mayor inestabilidad, mientras que un alfa bajo puede hacer que la convergencia sea
    más lenta pero más estable.

5. ¿Cuál de los dos algoritmos, SARSA o Q-learning, consideras que es más adecuado para 
   el problema del blackjack y por qué?
    Ambos algoritmos pueden ser adecuados para el problema del blackjack, pero Q-learning 
    puede ser más adecuado ya que es un algoritmo off-policy y puede aprender la política óptima
    independientemente de la política seguida durante el entrenamiento. SARSA, siendo on-policy,
    puede ser más sensible a la política de exploración utilizada y puede no converger a la
    política óptima si la exploración no es suficiente.

6. ¿Se puede explicar con cierta lógica del juego la política óptima encontrada por cada 
   algoritmo? ¿Qué acciones se toman en cada estado y por qué?
    En general, la política óptima encontrada por ambos algoritmos tiende a tomar "hit" cuando
    la puntuación del jugador es baja y "stand" cuando la puntuación es alta. Esto se debe a
    que tomar otra carta con una puntuación baja tiene un riesgo menor de pasarse de 21, mientras
    que con una puntuación alta, el riesgo de perder es mayor. La política también puede variar 
    dependiendo de la carta visible del dealer, ya que si el dealer tiene una carta alta,
    el jugador puede optar por tomar más riesgos para intentar ganar.
****************************************************************************************
"""
