from util import manhattanDistance
from game import Directions
import random, util

from game import Agent

class ReflexAgent(Agent):
  """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.
  """
  def __init__(self):
    self.lastPositions = []
    self.dc = None


  def getAction(self, gameState):
    """
    getAction chooses among the best options according to the evaluation function.
    """
    legalMoves = gameState.getLegalActions()
    scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
    bestScore = max(scores)
    bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
    chosenIndex = random.choice(bestIndices)
    return legalMoves[chosenIndex]

  def evaluationFunction(self, currentGameState, action):
    """
    The evaluation function takes in the current and proposed successor
    GameStates (pacman.py) and returns a number, where higher numbers are better.
    """
    successorGameState = currentGameState.generatePacmanSuccessor(action)
    return successorGameState.getScore()


def scoreEvaluationFunction(currentGameState):
  """
    This default evaluation function just returns the score of the state.
  """
  return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
  """
    This class provides some common elements to all of your
    multi-agent searchers.
  """

  def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
    self.index = 0 # Pacman is always agent index 0
    self.evaluationFunction = util.lookup(evalFn, globals())
    self.depth = int(depth)

######################################################################################
# Problem 1b: implementing minimax

class MinimaxAgent(MultiAgentSearchAgent):
  """
    Your minimax agent (problem 1)
  """

  def getAction(self, gameState):
    """
      Returns the minimax action from the current gameState using self.depth
      and self.evaluationFunction.
    """
    # ### START CODE HERE ###
    # Handle terminal state edge case where no actions are possible.
    if gameState.isWin() or gameState.isLose():
        return Directions.STOP

    def minimax_value(state, agentIndex, depth):
        num_agents = state.getNumAgents()
        
        # If terminal state, return evaluation
        if depth == 0 or state.isWin() or state.isLose():
            return self.evaluationFunction(state)

        # Pac-Man's turn (MAX node)
        if agentIndex == 0:
            max_val = -float('inf')
            for action in state.getLegalActions(agentIndex):
                successor = state.generateSuccessor(agentIndex, action)
                val = minimax_value(successor, 1, depth)
                max_val = max(max_val, val)
            return max_val

        # Ghosts' turn (MIN node)
        else:
            min_val = float('inf')
            next_agent = agentIndex + 1
            next_depth = depth
            
            if next_agent == num_agents:
                next_agent = 0
                next_depth -= 1

            for action in state.getLegalActions(agentIndex):
                successor = state.generateSuccessor(agentIndex, action)
                val = minimax_value(successor, next_agent, next_depth)
                min_val = min(min_val, val)
            return min_val

    best_action = None
    max_score = -float('inf')
    
    for action in gameState.getLegalActions(0):
        successor_state = gameState.generateSuccessor(0, action)
        score = minimax_value(successor_state, 1, self.depth)
        if score > max_score:
            max_score = score
            best_action = action
            
    return best_action
    # ### END CODE HERE ###

######################################################################################
# Problem 2a: implementing alpha-beta

class AlphaBetaAgent(MultiAgentSearchAgent):
  """
    Your minimax agent with alpha-beta pruning (problem 2)
  """

  def getAction(self, gameState):
    """
      Returns the minimax action using self.depth and self.evaluationFunction
    """
    # ### START CODE HERE ###
    # Handle terminal state edge case.
    if gameState.isWin() or gameState.isLose():
        return Directions.STOP

    def alpha_beta_pruning(state, agentIndex, depth, alpha, beta):
        num_agents = state.getNumAgents()

        if depth == 0 or state.isWin() or state.isLose():
            return self.evaluationFunction(state)

        # Pac-Man's turn (MAX node)
        if agentIndex == 0:
            max_val = -float('inf')
            for action in state.getLegalActions(agentIndex):
                successor = state.generateSuccessor(agentIndex, action)
                val = alpha_beta_pruning(successor, 1, depth, alpha, beta)
                max_val = max(max_val, val)
                if max_val > beta:
                    return max_val  # Prune
                alpha = max(alpha, max_val)
            return max_val

        # Ghosts' turn (MIN node)
        else:
            min_val = float('inf')
            next_agent = agentIndex + 1
            next_depth = depth
            if next_agent == num_agents:
                next_agent = 0
                next_depth -= 1

            for action in state.getLegalActions(agentIndex):
                successor = state.generateSuccessor(agentIndex, action)
                val = alpha_beta_pruning(successor, next_agent, next_depth, alpha, beta)
                min_val = min(min_val, val)
                if min_val < alpha:
                    return min_val  # Prune
                beta = min(beta, min_val)
            return min_val

    best_action = None
    max_score = -float('inf')
    alpha = -float('inf')
    beta = float('inf')
    
    for action in gameState.getLegalActions(0):
        successor_state = gameState.generateSuccessor(0, action)
        score = alpha_beta_pruning(successor_state, 1, self.depth, alpha, beta)
        if score > max_score:
            max_score = score
            best_action = action
        alpha = max(alpha, max_score)
        
    return best_action
    # ### END CODE HERE ###

######################################################################################
# Problem 3b: implementing expectimax

class ExpectimaxAgent(MultiAgentSearchAgent):
  """
    Your expectimax agent (problem 3)
  """

  def getAction(self, gameState):
    """
      Returns the expectimax action using self.depth and self.evaluationFunction
    """
    # ### START CODE HERE ###
    # Handle terminal state edge case.
    if gameState.isWin() or gameState.isLose():
        return Directions.STOP

    def expectimax_value(state, agentIndex, depth):
        num_agents = state.getNumAgents()

        if depth == 0 or state.isWin() or state.isLose():
            return self.evaluationFunction(state)

        # Pac-Man's turn (MAX node)
        if agentIndex == 0:
            max_val = -float('inf')
            for action in state.getLegalActions(agentIndex):
                successor = state.generateSuccessor(agentIndex, action)
                val = expectimax_value(successor, 1, depth)
                max_val = max(max_val, val)
            return max_val

        # Ghosts' turn (EXPECTATION node)
        else:
            legal_actions = state.getLegalActions(agentIndex)
            if not legal_actions:
                return self.evaluationFunction(state)

            expected_val = 0
            next_agent = agentIndex + 1
            next_depth = depth
            if next_agent == num_agents:
                next_agent = 0
                next_depth -= 1

            for action in legal_actions:
                successor = state.generateSuccessor(agentIndex, action)
                expected_val += expectimax_value(successor, next_agent, next_depth)
            
            return expected_val / len(legal_actions)

    best_action = None
    max_score = -float('inf')
    
    for action in gameState.getLegalActions(0):
        successor_state = gameState.generateSuccessor(0, action)
        score = expectimax_value(successor_state, 1, self.depth)
        if score > max_score:
            max_score = score
            best_action = action
            
    return best_action
    # ### END CODE HERE ###

######################################################################################
# Problem 4a (extra credit): creating a better evaluation function

def betterEvaluationFunction(currentGameState):
  """
    Your extreme, unstoppable evaluation function (problem 4).

    DESCRIPTION: This evaluation function is designed for aggressive, high-scoring play.
    It strongly incentivizes survival by applying a huge penalty for proximity to active ghosts.
    It encourages eating food by rewarding closeness to the nearest pellet and penalizing the
    total number of remaining food and capsules. The final score is a weighted combination
    of these heuristics, built on top of the base game score.
  """
  # ### START CODE HERE ###
  pacman_pos = currentGameState.getPacmanPosition()
  food_list = currentGameState.getFood().asList()
  ghost_states = currentGameState.getGhostStates()
  capsules = currentGameState.getCapsules()
  score = currentGameState.getScore()

  # 1. Ghost Proximity: Survival is the top priority.
  for ghost in ghost_states:
      dist = manhattanDistance(pacman_pos, ghost.getPosition())
      # If an active ghost is 1 step away, this state is disastrous.
      if ghost.scaredTimer == 0 and dist <= 1:
          return -float('inf')

  # 2. Food Evaluation: Winning the game is the main goal.
  if not food_list:
      return float('inf') # No food left means a win.

  # Calculate distance to the closest food pellet.
  min_food_dist = min([manhattanDistance(pacman_pos, food) for food in food_list])

  # 3. Feature Combination (Heuristics)
  # Reward for being close to food. Add a small constant to avoid division by zero.
  score += 1.0 / (min_food_dist + 1e-6)
  # Penalty for the number of food pellets remaining.
  score -= 4.0 * len(food_list)
  # Penalty for remaining capsules to encourage eating them.
  score -= 20 * len(capsules)

  return score
  # ### END CODE HERE ###

# Abbreviation
better = betterEvaluationFunction

