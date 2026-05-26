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
        self.gama = gama
        self.suma_crupier = None
        self.estados = tuple(
            (suma, carta, as_usable)
            for suma in range(12, 22)
            for carta in range(1, 11)
            for as_usable in [True, False]
        ) + ("terminal",)
        
    def estado_inicial(self):
        cartas_jugador = [self.reparte_carta(), self.reparte_carta()]
        cartas_crupier = [self.reparte_carta(), self.reparte_carta()]

        suma, as_usable = self.calcular_suma(cartas_jugador)
        carta_crupier = cartas_crupier[0]

        while suma < 12:
            cartas_jugador.append(self.reparte_carta())
            suma, as_usable = self.calcular_suma(cartas_jugador)

        return (suma, carta_crupier, as_usable)
    
    def reparte_carta(self):
        carta = int(random() * 13) + 1
        return min(carta, 10)

    def calcular_suma(self, cartas):
        suma = sum(cartas)
        tiene_as = 1 in cartas
        as_usable = tiene_as and (suma + 10 <= 21)
        if as_usable:
            suma += 10
        return suma, as_usable
    
    def acciones_legales(self, s):
        if self.es_terminal(s):
            return []
        return [0, 1] #0 = plantarse, 1 = pedir
    
    def recompensa(self, s, a, s_):
        suma, carta_crupier, as_usable = s

        if a == 1 and s_ == "terminal": #Se paso de 21
            return -1
        
        if a == 0: #Se planto, se compara con crupier
            if self.suma_crupier > 21 or suma > self.suma_crupier:
                return 1 #El jugador gana
            elif suma == self.suma_crupier:
                return 0 #Tablas
            else:
                return -1 #crupier gana
            
        return 0 #turno sin recompensa
    
    def transicion(self, s, a):
        suma, carta_crupier, as_usable = s

        if a == 1:
            nueva_carta = self.reparte_carta()
            if as_usable:
                nueva_suma = suma - 10 + nueva_carta
                nuevo_as_usable = (nueva_suma + 10 <= 21)
                if nuevo_as_usable:
                    nueva_suma += 10
            else:
                nueva_suma = suma + nueva_carta
                nuevo_as_usable = (1 == nueva_carta) and (nueva_suma + 10 <= 21)
                if nuevo_as_usable:
                    nueva_suma += 10
            if nueva_suma > 21:
                self.suma_crupier = None
                return "terminal"
            return (nueva_suma, carta_crupier, nuevo_as_usable)
        
        else:
            suma_crupier, _ = self.calcular_suma([carta_crupier, self.reparte_carta()])
            while suma_crupier < 17:
                suma_crupier, _ = self.calcular_suma([suma_crupier, self.reparte_carta()])
            self.suma_crupier = suma_crupier
            return "terminal"
    
    def es_terminal(self, s):
        return s == "terminal"


if __name__ == "__main__":

    blackjack = BlackJack(gama=1) # TODO: agregar los parámetros necesarios para el blackjack   

    # TODO: definir los parámetros de SARSA y Q-learning, luego crear las instancias 
    # de cada algoritmo
    Q_sarsa = SARSA( blackjack, alfa=0.1, epsilon=0.1, n_ep=100_000, n_iter=50)
    Q_ql = Q_learning( blackjack, alfa=0.1, epsilon=0.1, n_ep=100_000, n_iter=50)

    # Encuentra las políticas óptimas para cada algoritmo
    pi_s = PoliticaGreedy(Q_sarsa)
    pi_q = PoliticaGreedy(Q_ql)

    # Imprime las políticas óptimas para cada estado no terminal
    print("Estado".center(10) + '|' +  "SARSA".center(10) + '|' + "Q-learning".center(10))
    print("-"*10 + '|' + "-"*10 + '|' + "-"*10)
    for s in blackjack.estados:
        if not blackjack.es_terminal(s):
            print(str(s).center(10) + '|' 
                  + str(pi_s(s)).center(10) + '|' 
                  + str(pi_q(s)).center(10))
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