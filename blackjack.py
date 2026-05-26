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
        self.acciones = [0, 1]
        self.recompensas = {s: 0 for s in range(22)} 
        self.estados = {(suma_jugador, carta_crupier, as_usable, terminal) 
                        for suma_jugador in range(12, 22) 
                        for carta_crupier in range(1, 11) 
                        for as_usable in [True, False] 
                        for terminal in [True, False]}
        self.gama = gama
        self.suma_crupier_final = 0
    
    def repartir_cartas(self):
        carta = randint(1, 13)
        return min(carta, 10) 
    
    def sumar_cartas(self, cartas):
        suma = sum(cartas)
        as_usable = False
        if 1 in cartas and suma + 10 <= 21:
            suma += 10
            as_usable = True
        return suma, as_usable
        
    def estado_inicial(self):
        jugador_cartas = [self.repartir_cartas(), self.repartir_cartas()]
        self.cartas_crupier = [self.repartir_cartas(), self.repartir_cartas()]
        suma_jugador, as_usable = self.sumar_cartas(jugador_cartas)
        
        while suma_jugador < 12:
            jugador_cartas.append(self.repartir_cartas())
            suma_jugador, as_usable = self.sumar_cartas(jugador_cartas)
        
        carta_visible = self.cartas_crupier[0]
        return (suma_jugador, carta_visible, as_usable, False)
    
    def acciones_legales(self, s):
        if self.es_terminal(s):
            return []
        else:
            return self.acciones
    
    def recompensa(self, s, a, s_):
        if a == 1:
            if s_[0] > 21:
                return -1
            return 0
        
        if a == 0:
            jugador = s[0]
            crupier = self.suma_crupier_final
            if crupier > 21 or jugador > crupier:
                return 1
            elif jugador == crupier:
                return 0    
            else:
                return -1   
    
    def transicion(self, s, a):
        if a == 1:
            nueva_carta = self.repartir_cartas()
            nueva_suma = s[0] + nueva_carta
            as_usable = s[2]

            if nueva_carta == 1 and nueva_suma + 10 <= 21:
                nueva_suma += 10
                as_usable = True
            if nueva_suma > 21 and as_usable:
                nueva_suma -= 10
                as_usable = False
            
            return (nueva_suma, s[1], as_usable, nueva_suma > 21)
        
        if a == 0:
            suma_crupier, as_crupier = self.sumar_cartas(self.cartas_crupier)
            while suma_crupier < 17:
                nueva = self.repartir_cartas()
                self.cartas_crupier.append(nueva)
                suma_crupier, as_crupier = self.sumar_cartas(self.cartas_crupier)
            self.suma_crupier_final = suma_crupier
            return (s[0], s[1], s[2], True)  
    
    def es_terminal(self, s):
        return s[3]


if __name__ == "__main__":

    blackjack = BlackJack(gama=1)

    Q_sarsa = SARSA( blackjack, alfa=0.1, epsilon=0.1, n_ep=500000, n_iter=100)
    Q_learning = Q_learning( blackjack, alfa=0.1, epsilon=0.1, n_ep=500000, n_iter=100)

    # Encuentra las políticas óptimas para cada algoritmo
    pi_s = PoliticaGreedy(Q_sarsa)
    pi_q = PoliticaGreedy(Q_learning)

    # Imprime las políticas óptimas para cada estado no terminal
    print("Estado".center(35) + '|' +  "SARSA".center(10) + '|' + "Q-learning".center(10))
    print("-"*35 + '|' + "-"*10 + '|' + "-"*10)
    for s in blackjack.estados:
        if not blackjack.es_terminal(s):
            print(str(s).center(35) + '|' 
                  + str(pi_s(s)).center(10) + '|' 
                  + str(pi_q(s)).center(10))
    print("-"*35 + '|' + "-"*10 + '|' + "-"*10)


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
