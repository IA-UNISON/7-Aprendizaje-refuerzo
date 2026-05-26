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
            suma_crupier, _ = self.sumar_cartas(self.cartas_crupier)
            while suma_crupier < 17:
                nueva_carta = self.repartir_cartas()
                self.cartas_crupier.append(nueva_carta)
                suma_crupier, _ = self.sumar_cartas(self.cartas_crupier)
            self.suma_crupier_final = suma_crupier
            return (s[0], s[1], s[2], True)  
    
    def es_terminal(self, s):
        return s[3]


if __name__ == "__main__":

    blackjack = BlackJack(gama=1)

    Q_sarsa = SARSA( blackjack, alfa=0.1, epsilon=0.5, n_ep=400000, n_iter=20)
    Q_learning = Q_learning( blackjack, alfa=0.1, epsilon=0.5, n_ep=400000, n_iter=20)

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

    Los estados se representaron con una tupla que contiene la suma de las cartas del jugador, 
    la carta visible del crupier, si el jugador tiene un as usable y si el estado es terminal.
    Las acciones son 0 (plantarse) y 1 (pedir carta).
    Las recompensas son -1 (perder), 0 (empatar) y 1 (ganar). La recompensa en el blackjack natural
    es 1.5, pero para simplificar se asigna 1.
    Las transiciones dependen de la acción tomada. Si el jugador pide carta, se calcula la nueva 
    suma y si se pasa de 21. Si el jugador se planta, el crupier juega y se determina el resultado 
    final. 

2. ¿Cómo se pueden representar los estados del blackjack de manera eficiente para el 
    aprendizaje por refuerzo?

    Con la tupla mencionada en el punto anterior, es eficiente ya que aplica la propiedad de Markov,
    donde solo se necesita el estado actual y no el historial completo de cartas. Ademas, se limita 
    la suma del jugador a un rango de 12 a 21, lo que reduce el espacio de estados y facilita el 
    aprendizaje.

3. ¿Qué pasa si se modifica el valor de epsilón de la política epsilon-greedy?
    
    Si el epsilon es alto, se prioriza la exploracion, donde se tomaran decisiones aleatorias frecuentemente
    pero el aprenizaje es lento. Ahora, si el epsilon es bajo, se prioriza la explotacion, donde las decisiones
    se basan en el conocimiento actual, lo que puede llevar a una convergencia mas rapida pero tambien a quedarse
    atrapado en una politica suboptima. 

4. ¿Cómo afecta el valor de alfa en la convergencia de los algoritmos SARSA y Q-learning?
    
    Como el blackjack tiene mucha varianza, un alfa alto puede causar que el aprendizaje sea inestable, ya que las 
    actualizaciones pueden ser demasiado grandes y llevar a que se aleje de la politica optima. En cambio, un alfa
    bajo puede hacer que el aprendizaje sea lento gracias a las actualizaciones pequeñas pero es mas estable.

5. ¿Cuál de los dos algoritmos, SARSA o Q-learning, consideras que es más adecuado para 
   el problema del blackjack y por qué?

   Q-Learning es mejor para el blackjack ya que es independiente de la politica y SARSA si depende de la politica. 
   Entonces Q-Learning aprende el valor de la accion optima sin importar que acciones se tomen, mientras que SARSA 
   aprende el valor de la accion que se toma y esto puede llevar a usar una politica suboptima si se tomaron malas
   decisiones. Entonces, como en el blackjack no se penaliza por explorar Q-Learning es mas adecuado.

6. ¿Se puede explicar con cierta lógica del juego la política óptima encontrada por cada 
   algoritmo? ¿Qué acciones se toman en cada estado y por qué?

   Ambos algoritmos toman las mismas decisiones la mayoria de ocasiones como plantarse cuando la suma de las cartas 
   son 19, 20 y 21. Piden carta cuando tienen 12 a 14, ya entre 15 y 16 pueden variar entre si, por ejemplo, a lo 
   mejor el SARSA prefiere pedir una carta con 15 si el crupier tiene una carta de valor alto mientras que el Q-Learning 
   mejor se planta.

****************************************************************************************
"""
