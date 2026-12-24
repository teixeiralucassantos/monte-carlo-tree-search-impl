"""Monte Carlo tree search with UCB1 for two-player games, built from scratch."""

from .mcts import Node, mcts_search
from .tic_tac_toe import TicTacToeState

__version__ = "0.1.0"

__all__ = ["Node", "mcts_search", "TicTacToeState"]
