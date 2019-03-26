# valueIterationAgents.py
# -----------------------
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


# valueIterationAgents.py
# -----------------------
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


import mdp, util

from learningAgents import ValueEstimationAgent
import collections

class ValueIterationAgent(ValueEstimationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A ValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100):
        """
          Your value iteration agent should take an mdp on
          construction, run the indicated number of iterations
          and then act according to the resulting policy.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state, action, nextState)
              mdp.isTerminal(state)
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

        """ This value iteration uses V(s') from previous iteration table """
    def runValueIteration(self):
        # Write value iteration code here
        #print(self.mdp.getStates())
        #print(self.mdp.getPossibleActions((1,0)))
        #print(self.mdp.getTransitionStatesAndProbs((1,0), 'east'))
        #print(self.mdp.getReward((1,0), 'north', (2,0)))
        #print(self.mdp.isTerminal((1,0)))
        #print(self.values)
        #print(self.mdp.getPossibleActions('TERMINAL_STATE'))

        iterationValueTable = util.Counter()    # temporary v table to store values of V(s)

        for _ in range(self.iterations):
            runOnce = util.Counter()    # dict to check if state value is changed at least once per iteration

            for states in (self.mdp.getStates()):
                for actions in self.mdp.getPossibleActions(states):
                    expectedValue = 0
                    possibleNextStates = self.mdp.getTransitionStatesAndProbs(states, actions)

                    for nextStates in possibleNextStates:
                        expectedValue += nextStates[1] * (self.mdp.getReward(states, actions, nextStates[0])+
                        self.discount*self.getValue(nextStates[0]))


                    # in each iteration, for each state overwrite value from
                    # previous iteration initially and then compare and update
                    if runOnce[states] == 0:
                        iterationValueTable[states] = expectedValue
                        runOnce[states] = 1
                    else:
                        iterationValueTable[states] = max(iterationValueTable[states], expectedValue)

            self.values = iterationValueTable.copy() # save v table values

    def getValue(self, state):
        """
          Return the value of the state (computed in __init__).
        """
        return self.values[state]


    def computeQValueFromValues(self, state, action):
        """
          Compute the Q-value of action in state from the
          value function stored in self.values.
        """
        qValue = 0
        possibleNextStates = self.mdp.getTransitionStatesAndProbs(state, action)
        for nextStates in possibleNextStates:
            qValue += nextStates[1] * (self.mdp.getReward(state, action, nextStates[0])
            + self.discount * self.getValue(nextStates[0]))

        return qValue

    def computeActionFromValues(self, state):
        """
          The policy is the best action in the given state
          according to the values currently stored in self.values.

          You may break ties any way you see fit.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return None.
        """
        if state == 'TERMINAL_STATE':
            return None
        else:
            action = self.mdp.getPossibleActions(state)[0]
            qvalue = self.computeQValueFromValues(state, action)
            for actions in self.mdp.getPossibleActions(state):
                nextQvalue = self.computeQValueFromValues(state, actions)
                if nextQvalue > qvalue:
                    action = actions
                    qvalue = nextQvalue
            return action

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        "Returns the policy at the state (no exploration)."
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)

class AsynchronousValueIterationAgent(ValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        An AsynchronousValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs cyclic value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 1000):
        """
          Your cyclic value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy. Each iteration
          updates the value of only one state, which cycles through
          the states list. If the chosen state is terminal, nothing
          happens in that iteration.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state)
              mdp.isTerminal(state)
        """
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):

        mod = len(self.mdp.getStates())
        states = self.mdp.getStates()
        stateIndex = 0
        actionValue = []

        for _ in range(self.iterations):
            state = states[stateIndex]

            actionValue = []
            for actions in self.mdp.getPossibleActions(state):

                expectedValue = 0
                possibleNextStates = self.mdp.getTransitionStatesAndProbs(state, actions)

                for nextStates in possibleNextStates:
                    expectedValue += nextStates[1] * (self.mdp.getReward(state, actions, nextStates[0])+
                    self.discount * self.getValue(nextStates[0]))

                actionValue.append(expectedValue)

            if len(actionValue) > 0:
                self.values[state] = max(actionValue)
            else:
                self.values[state] = 0

            stateIndex = (stateIndex+1) % mod

class PrioritizedSweepingValueIterationAgent(AsynchronousValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A PrioritizedSweepingValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs prioritized sweeping value iteration
        for a given number of iterations using the supplied parameters.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100, theta = 1e-5):
        """
          Your prioritized sweeping value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy.
        """
        self.theta = theta
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):
        predecessor = dict()

        # compute predecessors
        for state in self.mdp.getStates():
            for action in self.mdp.getPossibleActions(state):
                for nextState in self.mdp.getTransitionStatesAndProbs(state, action):
                    if nextState[1] > 0:
                        if nextState[0] not in predecessor:
                            predecessor[nextState[0]] = {state}
                        else:
                            predecessor[nextState[0]].add(state)

        #print("#debug predecessor", predecessor)

        pq = util.PriorityQueue()

        # add states in priority queue
        for state in self.mdp.getStates():
            if not self.mdp.isTerminal(state):
                diff = abs(self.values[state]-max(self.getQValue(state,action) for action in self.mdp.getPossibleActions(state)))
                pq.push(state, -1*diff)
                #print("#debug priority queue: ", pq.heap)

        # add pres to priority queue
        for i in range(self.iterations):
            if pq.isEmpty():
                return
            else:
                state = pq.pop()
                if not self.mdp.isTerminal(state):
                    self.values[state] = max(self.getQValue(state,action) for action in self.mdp.getPossibleActions(state))
                for pre in predecessor[state]:
                    diff = abs(self.values[pre]-max(self.getQValue(pre,action) for action in self.mdp.getPossibleActions(pre)))
                    if diff > self.theta:
                        pq.update(pre, -1*diff)
