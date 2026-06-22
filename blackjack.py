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
    s = (suma_jugador, carta_dealer, as_usable, terminado, bj, resultado)
    suma_jugador        : int en [12, 21]
    carta_dealer        : int en [1, 10]   
    as_usable           : bool
    terminado           : bool 
    bj_natural          : bool 
    resultado           : float
    acciones            : [0, 1]
    
    """
    def __init__(self, gama):
        self.gama = gama
        sumas, cartas, ases = range(12, 22), range(1, 11), (True, False)
        
        normales = tuple((s, c, a, False, False, 0.0) for s in sumas for c in cartas for a in ases)
        
        naturales = tuple((21, c, a, False, True, 0.0) for c in cartas for a in ases)
        
        terminal = ((0, 0, False, True, False, 0.0),)

        self.estados = normales + naturales + terminal
    
    #Funciones auxiliares
    def reparte_carta(self):

        r = random()
        if r < 4 / 13:
            return 10
        return randint(1, 9)
    
    def suma_mano(self, cartas):
        
        suma = sum(cartas)
        as_usable = 1 in cartas and suma + 10 <= 21
        if as_usable:
            suma += 10  
        return suma, as_usable

    def agregar_carta(self, suma, as_usable, carta):
        
        if carta == 1:
            if suma + 11 <= 21:
                suma += 11
                as_usable_local = True
            else:
                suma += 1
                as_usable_local = False
            as_usable = as_usable or as_usable_local
        else:
            suma += carta

        if suma > 21 and as_usable:
            suma -= 10
            as_usable = False

        return suma, as_usable

    def _turno_dealer(self, carta_dealer):
    
        oculta = self.reparte_carta()
        suma, as_usable = self.suma_mano([carta_dealer, oculta])
        while suma < 17:
            carta = self.reparte_carta()
            suma, as_usable = self.agregar_carta(suma, as_usable, carta)
        return suma
    #Fin de las funciones auxiliares

    def estado_inicial(self):
        c1, c2 = self.reparte_carta(), self.reparte_carta()
        suma, as_usable = self.suma_mano([c1, c2])
        carta_dealer = self.reparte_carta()


        if suma == 21:
            return (21, carta_dealer, as_usable, False, True, 0.0)

        while suma < 12:
            carta = self.reparte_carta()
            suma, as_usable = self.agregar_carta(suma, as_usable, carta)

        return (suma, carta_dealer, as_usable, False, False, 0.0)
        
    
    def acciones_legales(self, s):
        if self.es_terminal(s):
            return []
        return [0, 1]
    
    def recompensa(self, s, a, s_):
        return s_[5]
    
    def transicion(self, s, a):
        suma, carta_dealer, as_usable, _, bj_natural, _ = s

        if bj_natural:
            return (0, 0, False, True, False, 1.5)

        if a == 1:  
            carta = self.reparte_carta()
            suma_, as_usable_ = self.agregar_carta(suma, as_usable, carta)
            if suma_ > 21:
                return (0, 0, False, True, False, -1.0)
            return (suma_, carta_dealer, as_usable_, False, False, 0.0)

        suma_dealer = self._turno_dealer(carta_dealer)

        if suma_dealer > 21:
            resultado = 1.0
        elif suma > suma_dealer:
            resultado = 1.0
        elif suma == suma_dealer:
            resultado = 0.0                       
        else:
            resultado = -1.0                      

        return (0, 0, False, True, False, resultado)
    
    def es_terminal(self, s):
        return s[3]


if __name__ == "__main__":

    blackjack = BlackJack(gama=1) 

    Q_sarsa = SARSA( blackjack, alfa=0.05, epsilon=0.1, n_ep=150_000, n_iter=20)
    Q_learning = Q_learning( blackjack, alfa=0.05, epsilon=0.1, n_ep=150_000, n_iter=20)

    # Encuentra las políticas óptimas para cada algoritmo
    pi_s = PoliticaGreedy(Q_sarsa)
    pi_q = PoliticaGreedy(Q_learning)

    # Imprime las políticas óptimas para cada estado no terminal
    print("Estado".center(10) + '|' +  "SARSA".center(10) + '|' + "Q-learning".center(10))
    print("-"*10 + '|' + "-"*10 + '|' + "-"*10)
    for s in blackjack.estados:
        if not blackjack.es_terminal(s) and not s[4]:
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
