# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        #print("#debug scores: ", scores)
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        # extracting grid dimensions from food grid
        gridWidth = newFood.width
        gridHeight = newFood.height
        disGhost = gridHeight + gridWidth
        nearFood = gridWidth+gridHeight

        # DEBUG
        #print("#debug successorGameState: ", str(successorGameState))
        #print("#debug newPos: ", newPos)
        #print("#debug newFood: ", newFood)
        #print("#debug newGhostStates: ", str(newGhostStates[0].getPosition()))
        #print("#debug newScaredTimes: ", newScaredTimes)
        #print("#debug successorGameState.getScore(): ", successorGameState.getScore())

        # find manhattanDistance to nearest ghost
        for ghosts in newGhostStates:
            disGhost = min(disGhost, manhattanDistance(newPos, ghosts.getPosition()))

        # if not near ghost go where manhattanDistance
        #  to nearest food is least and score is more
        if disGhost > 2:
            for j in range(gridHeight):
                for i in range(gridWidth):
                    if newFood[i][j] == True:
                        nearFood = min(nearFood, manhattanDistance(newPos, [i,j]))
            return 1/(nearFood+1) + successorGameState.getScore() # add 1 to prevent divide by zero error
        else:
                # go where manhattanDistance to nearest ghost is more
                return disGhost

def scoreEvaluationFunction(currentGameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """

        def value(state, depth):
            if depth == self.depth * state.getNumAgents() or state.isWin() or state.isLose():
                return None, self.evaluationFunction(state)
            agent = depth % state.getNumAgents()
            if agent == 0:
                return maxvalue(state, depth)
            return minvalue(state, depth)

        def maxvalue(state, depth):
            agent = depth % state.getNumAgents()
            bestAction, v = None, float("-inf")
            for action in state.getLegalActions(agent):
                _, val = value(state.generateSuccessor(agent, action), depth+1)
                bestAction, v = max((action, val), (bestAction, v), key=lambda x:x[1])
            return bestAction, v

        def minvalue(state, depth):
            agent = depth % state.getNumAgents()
            bestAction, v = None, float("inf")
            for action in state.getLegalActions(agent):
                _, val = value(state.generateSuccessor(agent, action), depth+1)
                bestAction, v = min((action, val), (bestAction, v), key=lambda x:x[1])
            return bestAction, v

        finalAction, _= value(gameState, self.index)
        return finalAction

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """

        def value(state, depth, alpha, beta):
            if depth == self.depth * state.getNumAgents() or state.isWin() or state.isLose():
                return None, self.evaluationFunction(state)
            agent = depth % state.getNumAgents()
            if agent == 0:
                return maxvalue(state, depth, alpha, beta)
            return minvalue(state, depth, alpha, beta)

        def maxvalue(state, depth, alpha, beta):
            agent = depth % state.getNumAgents()
            bestAction, v = None, float("-inf")
            for action in state.getLegalActions(agent):
                _, val = value(state.generateSuccessor(agent, action), depth+1, alpha, beta)
                bestAction, v = max((action, val), (bestAction, v), key=lambda x:x[1])
                if v > beta:
                    return bestAction, v
                alpha = max(alpha, v)
            return bestAction, v

        def minvalue(state, depth, alpha, beta):
            agent = depth % state.getNumAgents()
            bestAction, v = None, float("inf")
            for action in state.getLegalActions(agent):
                _, val = value(state.generateSuccessor(agent, action), depth+1, alpha, beta)
                bestAction, v = min((action, val), (bestAction, v), key=lambda x:x[1])
                if v < alpha:
                    return bestAction, v
                beta = min(beta, v)
            return bestAction, v

        finalAction, _= value(gameState, self.index, float("-inf"), float("inf"))
        return finalAction


class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        def value(state, depth):
            if depth == self.depth * state.getNumAgents() or state.isWin() or state.isLose():
                return None, self.evaluationFunction(state)
            agent = depth % state.getNumAgents()
            if agent == 0:
                return maxvalue(state, depth)
            return expvalue(state, depth)

        def maxvalue(state, depth):
            agent = depth % state.getNumAgents()
            bestAction, v = None, float("-inf")
            for action in state.getLegalActions(agent):
                _, val = value(state.generateSuccessor(agent, action), depth+1)
                bestAction, v = max((action, val), (bestAction, v), key=lambda x:x[1])
            return bestAction, v

        def expvalue(state, depth):
            agent = depth % state.getNumAgents()
            bestAction, e = None, float("inf")
            actionValues = []
            for action in state.getLegalActions(agent):
                _, val = value(state.generateSuccessor(agent, action), depth+1)
                actionValues.append(val)
            return bestAction, sum(actionValues)/len(actionValues)

        finalAction, _= value(gameState, self.index)
        return finalAction

def betterEvaluationFunction(currentGameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    "*** YOUR CODE HERE ***"
    newPos = currentGameState.getPacmanPosition()
    newFood = currentGameState.getFood()
    newGhostStates = currentGameState.getGhostStates()
    newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]
    # extracting grid dimensions from food grid
    gridWidth = newFood.width
    gridHeight = newFood.height
    disGhost = gridHeight + gridWidth
    nearFood = gridWidth+gridHeight

    # find manhattanDistance to nearest ghost
    for ghosts in newGhostStates:
        disGhost = min(disGhost, manhattanDistance(newPos, ghosts.getPosition()))

    # if not near ghost go where manhattanDistance
    #  to nearest food is least and score is more
    if disGhost > 2 or min(newScaredTimes) > 2:
        for j in range(gridHeight):
            for i in range(gridWidth):
                if newFood[i][j] == True:
                    nearFood = min(nearFood, manhattanDistance(newPos, [i,j]))
        # added sum of newscared times to incentivise eating power pellet
        # added random int as in some cases thrashes due to depth 4 states having same value
        # espeially when deciding between a power pellet and food pellet
        # this increased thrashing when very less pellets available, due to random dominating the evaluation
        return 1/(nearFood+1) + currentGameState.getScore() + sum(newScaredTimes) + (random.randint(1,200)/100) # add 1 to prevent divide by zero error
    else:
        # go where manhattanDistance to nearest ghost is more
        return disGhost

# Abbreviation
better = betterEvaluationFunction
