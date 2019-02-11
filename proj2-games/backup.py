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
from game import Actions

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
class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()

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
                    mi,mj = i,j
        problem = PositionSearchProblem(currentGameState, lambda x:1,(mi,mj))
        return len(breadthFirstSearch(problem)) + currentGameState.getScore() + 1/(nearFood+1)
        #return 1/(nearFood+1) + currentGameState.getScore() # add 1 to prevent divide by zero error
    else:
            # go where manhattanDistance to nearest ghost is more
            return disGhost

class PositionSearchProblem(SearchProblem):
    """
    A search problem defines the state space, start state, goal test, successor
    function and cost function.  This search problem can be used to find paths
    to a particular point on the pacman board.

    The state space consists of (x,y) positions in a pacman game.

    Note: this search problem is fully specified; you should NOT change it.
    """

    def __init__(self, gameState, costFn = lambda x: 1, goal=(1,1), start=None, warn=True, visualize=True):
        """
        Stores the start and goal.

        gameState: A GameState object (pacman.py)
        costFn: A function from a search state (tuple) to a non-negative number
        goal: A position in the gameState
        """
        self.walls = gameState.getWalls()
        self.startState = gameState.getPacmanPosition()
        if start != None: self.startState = start
        self.goal = goal
        self.costFn = costFn
        #self.visualize = visualize
        #if warn and (gameState.getNumFood() != 1 or not gameState.hasFood(*goal)):
        #    print('Warning: this does not look like a regular search maze')

        # For display purposes
        self._visited, self._visitedlist, self._expanded = {}, [], 0 # DO NOT CHANGE

    def getStartState(self):
        return self.startState

    def isGoalState(self, state):
        isGoal = state == self.goal

        # For display purposes only
        #if isGoal and self.visualize:
        #    self._visitedlist.append(state)
        #    import __main__
        #    if '_display' in dir(__main__):
        #        if 'drawExpandedCells' in dir(__main__._display): #@UndefinedVariable
        #            __main__._display.drawExpandedCells(self._visitedlist) #@UndefinedVariable

        return isGoal

    def getSuccessors(self, state):
        """
        Returns successor states, the actions they require, and a cost of 1.

         As noted in search.py:
             For a given state, this should return a list of triples,
         (successor, action, stepCost), where 'successor' is a
         successor to the current state, 'action' is the action
         required to get there, and 'stepCost' is the incremental
         cost of expanding to that successor
        """

        successors = []
        for action in [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]:
            x,y = state
            dx, dy = Actions.directionToVector(action)
            nextx, nexty = int(x + dx), int(y + dy)
            if not self.walls[nextx][nexty]:
                nextState = (nextx, nexty)
                cost = self.costFn(nextState)
                successors.append( ( nextState, action, cost) )

        # Bookkeeping for display purposes
        #self._expanded += 1 # DO NOT CHANGE
        #if state not in self._visited:
        #    self._visited[state] = True
        #    self._visitedlist.append(state)

        return successors

    def getCostOfActions(self, actions):
        """
        Returns the cost of a particular sequence of actions. If those actions
        include an illegal move, return 999999.
        """
        if actions == None: return 999999
        x,y= self.getStartState()
        cost = 0
        for action in actions:
            # Check figure out the next state and see whether its' legal
            dx, dy = Actions.directionToVector(action)
            x, y = int(x + dx), int(y + dy)
            if self.walls[x][y]: return 999999
            cost += self.costFn((x,y))
        return cost



def breadthFirstSearch(problem):
    """Search the shallowest nodes in the search tree first."""
    "*** YOUR CODE HERE ***"
    answer = []
    closed = set()
    priority = 0
    fringe = util.PriorityQueue()
    # node has position and direction list
    fringe.push((problem.getStartState(),[]), priority)

    while True:
        if fringe.isEmpty():
            break

        node = fringe.pop()

        if problem.isGoalState(node[0]):
            answer = node[1]
            break

        if node[0] not in closed:
            closed.add(node[0])

            for child in problem.getSuccessors(node[0]):
                # append child direction to parent path
                fringe.push((child[0],node[1]+[child[1]]),priority)

            priority += 1

    return answer

# Abbreviation
better = betterEvaluationFunction
