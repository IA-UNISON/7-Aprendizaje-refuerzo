"""
El problema del blackjack simplificado como un problema de aprendizaje por refuerzo

"""

from RL import MDPsim, SARSA, Q_learning, PoliticaGreedy
from random import random, randint

class BlackJack(MDPsim):
    """
    Clase que representa un MDP para el problema del jugador.
    
    El jugador tiene un capital inicial y el objetivo es llegar a un capital
    objetivo o quedarse sin dinero.
    
    """
    def __init__(self, gama):
        self.estados = [
            (suma, dealer, as_usable)
            for suma      in range(12, 22)
            for dealer    in range(1, 11)
            for as_usable in (True, False)
        ]
        self.gama = gama
        
    def _reparte_carta(self):
        r = randint(1,13)
        return min(r,10)
    
    def _calcular_suma(self, cartas):
        suma = 0
        ases = 0

        for carta in cartas:
            if carta == 1:
                ases += 1
                suma += 11
            else:
                suma += carta

        as_usable = ases > 0
        while suma > 21 and ases > 0:
            suma -= 10
            ases -= 1
            as_usable = ases > 0
        
        return suma, as_usable
    

    def estado_inicial(self):
        cartas_jugador = [self._reparte_carta(), self._reparte_carta()]
        cartas_dealer = [self._reparte_carta(), self._reparte_carta()]

        carta_visible = cartas_dealer[0]
        self._cartas_dealer = cartas_dealer

        suma_jugador, as_usable = self._calcular_suma(cartas_jugador)
        if suma_jugador == 21:
            self._recompensa_final = 1.5
            return (suma_jugador, carta_visible, as_usable)
        
        while suma_jugador < 12:
            cartas_jugador.append(self._reparte_carta())
            suma_jugador, as_usable = self._calcular_suma(cartas_jugador)
        
        self._recompensa_final = None
        return (suma_jugador, carta_visible, as_usable)

    def acciones_legales(self, s):
        if self.es_terminal (s):
            return []
        return [0,1]
    
    def recompensa(self, s, a, s_):
        suma_jugador, _, _ = s

        if self._recompensa_final == 1.5:
            return 1.5
        
        if a == 1:
            if self.es_terminal(s_):
                return -1
            return 0
        
        cartas_dealer = list(self._cartas_dealer)
        suma_dealer, _ = self._calcular_suma(cartas_dealer)
 
        while suma_dealer < 17:
            cartas_dealer.append(self._reparte_carta())
            suma_dealer, _ = self._calcular_suma(cartas_dealer)
 
        if suma_dealer > 21:
            return 1
        elif suma_jugador > suma_dealer:
            return 1
        elif suma_jugador == suma_dealer:
            return 0
        else:
            return -1
    
    def transicion(self, s, a):
        suma_jugador,carta_visible, as_usable = s

        if a == 1:
            nueva_carta = self._reparte_carta()
            nueva_suma = suma_jugador + nueva_carta

            nuevo_as_usable = as_usable
            if nueva_suma > 21 and nuevo_as_usable:
                nueva_suma -= 10
                nuevo_as_usable = False

            if nueva_suma > 21:
                return(nueva_suma, carta_visible, nuevo_as_usable)
        
            return (nueva_suma, carta_visible, nuevo_as_usable)
        
        else:
            return (22, carta_visible, as_usable)
        
    def es_terminal(self, s):
        suma_jugador, _, _ = s
        return suma_jugador > 21

if __name__ == "__main__":

    blackjack = BlackJack(gama=1)

    Q_sarsa = SARSA(
        blackjack,
        alfa=0.1,
        epsilon=0.1,
        n_ep=500_000,
        n_iter=1000
    )

    Q_qlearning = Q_learning(
        blackjack,
        alfa=0.1,
        epsilon=0.1,
        n_ep=500_000,
        n_iter=1000
    )

    pi_s = PoliticaGreedy(Q_sarsa)
    pi_q = PoliticaGreedy(Q_qlearning)

    print("Estado".center(10) + '|' +  "SARSA".center(10) + '|' + "Q-learning".center(10))
    print("-"*10 + '|' + "-"*10 + '|' + "-"*10)

    for s in blackjack.estados:
        if not blackjack.es_terminal(s):
            print(
                str(s).center(10) + '|'
                + str(pi_s(s)).center(10) + '|'
                + str(pi_q(s)).center(10)
            )

    print("-"*10 + '|' + "-"*10 + '|' + "-"*10)


"""
****************************************************************************************
Responde las siguientes preguntas:

1. ¿Cuáles son los estados, acciones, recompensas y transiciones en el problema del 
    blackjack?  

2. ¿Cómo se pueden representar los estados del blackjack de manera eficiente para el 
    aprendizaje por refuerzo?

3. ¿Qué pasa si se modifica el valor de epsilón de la política epsilon-greedy?

4. ¿Cómo afecta el valor de alfa en la convergencia de los algoritmos SARSA y Q-learning?

5. ¿Cuál de los dos algoritmos, SARSA o Q-learning, consideras que es más adecuado para 
   el problema del blackjack y por qué?

6. ¿Se puede explicar con cierta lógica del juego la política óptima encontrada por cada 
   algoritmo? ¿Qué acciones se toman en cada estado y por qué?
****************************************************************************************
"""
