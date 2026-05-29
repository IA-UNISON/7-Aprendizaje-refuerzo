from RL import MDPsim, SARSA, Q_learning, PoliticaGreedy
from random import random, randint

class BlackJack(MDPsim):

    def __init__(self, gama):
        self.gama = gama
        self.acciones = [0, 1] 

        self.estados = [
            (suma, dealer, usable)
            for suma in range(12, 22)
            for dealer in range(1, 11)
            for usable in (False, True)
        ]

        super().__init__(self.estados, gama)

    # helpers

    def draw_card(self):
        """
        Como la baraja es infinita solo uso las probabilidades de sacar las cartas
        """
        if random() < 4/13:
            return 10
        return randint(1, 9)

    def add_card(self, suma, usable, card):
        suma += card

        if card == 1 and suma + 10 <= 21:
            suma += 10
            usable = True

        if suma > 21 and usable:
            suma -= 10
            usable = False

        return suma, usable

    # -------- MDP --------

    def estado_inicial(self):
        suma = 0
        usable = False

        while suma < 12:
            card = self.draw_card()
            suma, usable = self.add_card(suma, usable, card)

        dealer = self.draw_card()
        return (suma, dealer, usable)

    def acciones_legales(self, s):
        if self.es_terminal(s):
            return []
        return self.acciones

    def transicion(self, s, a):
        suma, dealer, usable = s

        if a == 1: 
            card = self.draw_card()
            suma, usable = self.add_card(suma, usable, card)

            if suma > 21:
                return None 
            return (suma, dealer, usable)

        if a == 0: 
            return None 

    def recompensa(self, s, a, s_):
        suma, dealer, usable = s

        if a == 1:  
            if s_ is None:
                return -1
            return 0

        if a == 0:  
            dealer_sum = dealer
            dealer_usable = (dealer == 1)

            card = self.draw_card()
            dealer_sum, dealer_usable = self.add_card(dealer_sum, dealer_usable, card)

            while dealer_sum < 17:
                card = self.draw_card()
                dealer_sum, dealer_usable = self.add_card(dealer_sum, dealer_usable, card)

            if dealer_sum > 21:
                return 1
            if suma > dealer_sum:
                return 1
            if suma == dealer_sum:
                return 0
            return -1

    def es_terminal(self, s):
        return s is None


if __name__ == "__main__":

    blackjack = BlackJack(gama=1)

    alfa = 0.1
    epsilon = 0.1
    n_ep = 100000
    n_iter = 100

    Q_sarsa = SARSA(blackjack, epsilon=epsilon, alfa=alfa, n_ep=n_ep, n_iter=n_iter)
    Q_learning = Q_learning(blackjack, epsilon=epsilon, alfa=alfa, n_ep=n_ep, n_iter=n_iter)

    pi_s = PoliticaGreedy(Q_sarsa)
    pi_q = PoliticaGreedy(Q_learning)

    print("Estado".center(20) + '|' +  "SARSA".center(10) + '|' + "Q-learning".center(10))
    print("-"*20 + '|' + "-"*10 + '|' + "-"*10)
    for s in blackjack.estados:
        print(str(s).center(20) + '|' \
              + str(pi_s(s)).center(10) + '|' \
              + str(pi_q(s)).center(10))


"""
****************************************************************************************
Responde las siguientes preguntas:

1. ¿Cuáles son los estados, acciones, recompensas y transiciones en el problema del 
    blackjack?  
    Los estados son todas las tuplas que incluyen la suma de cartas del jugador, la 
    carta visible que tiene el dealer y si el jugador tiene un as usable o no.
    Las acciones son simplemente pedir carta (1) o plantarse (0)
    Las transiciones dependen de la jugada que escoja el jugador, si pide carta se llega
    a otro estado, si se escoge plantarse es terminal y el dealer juega. 

2. ¿Cómo se pueden representar los estados del blackjack de manera eficiente para el 
    aprendizaje por refuerzo?
    Usar una tupla con esos 3 elementos y reducir el espacio de estados de las cartas del 
    jugador a 12, 21.

3. ¿Qué pasa si se modifica el valor de epsilón de la política epsilon-greedy?
    Con un valor alto de epsilon el agente explora mas y eso ayuda a descubrir
    mejores estrategias pero hace el aprendizaje mas lento. Un valor bajo de epsilon
    se explota mas lo aprendido pero es posible que se quede con una politica suboptima.

4. ¿Cómo afecta el valor de alfa en la convergencia de los algoritmos SARSA y Q-learning?
    Controla que tanto se actualizan los valores Q, un valor alto hace que el aprendizaje sea rapido
    pero tal vez mas inestable, y viceversa con uno lento.

5. ¿Cuál de los dos algoritmos, SARSA o Q-learning, consideras que es más adecuado para 
   el problema del blackjack y por qué?
   Q learning ya que aprende la política óptima directamente.

6. ¿Se puede explicar con cierta lógica del juego la política óptima encontrada por cada 
   algoritmo? ¿Qué acciones se toman en cada estado y por qué?
   Con suma de cartas de por ejemplo 20 o 21 siempre se planta obviamente.
   Con valores de alrededor de 12 a 16 se decide en base a la carta que esta mostrando 
   el dealer y el algoritmo pide si el dealer tiene una carta fuerte.
   Toma mas riesgos cuando hay un as utilizable.
   
****************************************************************************************
"""
