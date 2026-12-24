"""Monte Carlo tree search (MCTS) with UCB1 - built from scratch -
a game-tree search that, unlike minimax, never needs a hand-
written position evaluator: it estimates how good a move is purely
by playing many random games out to the end and seeing who tends
to win.

## Four phases, repeated many times

Each iteration walks the same tree through four steps: **selection**
descends from the root through already-explored nodes, always
picking the child with the highest UCB1 score; **expansion** adds
one new, previously-untried child once a node with unexplored
moves is reached; **simulation** plays uniformly random moves from
that new node all the way to a terminal state; **backpropagation**
walks back up to the root, crediting every ancestor with the
simulation's outcome from the perspective of whichever player made
the move leading into it.

## UCB1 balances exploitation and exploration

A child's score is `wins/visits + C * sqrt(2*ln(parent.visits) /
visits)`: the first term favors moves that have won often so far
(exploitation), the second grows for children visited rarely
relative to their parent (exploration), so the search keeps
sampling promising-looking but under-tried moves instead of
fixating early on whichever move got lucky first.

## Any two-player game fits, via one small interface

`mcts_search` works with any state object exposing
`current_player()`, `legal_moves()`, `apply_move(move)` (returning
a *new* state, never mutating), `is_terminal()` and `winner()`
(the winning player, or `None` for a draw) - this module never
looks at a board. A Tic-Tac-Toe implementation of that interface
lives alongside it purely as a fixture for exercising the search
against a known, fully-understood game.
"""

from __future__ import annotations

import math
import random

__all__ = ["mcts_search", "Node"]


class Node:
    """One tree node: a game state reached by a particular move,
    and the search statistics accumulated there so far."""

    __slots__ = ("state", "parent", "move", "player_just_moved", "children", "untried_moves", "visits", "wins")

    def __init__(self, state, parent=None, move=None) -> None:
        self.state = state
        self.parent = parent
        self.move = move
        self.player_just_moved = parent.state.current_player() if parent is not None else None
        self.children: list[Node] = []
        self.untried_moves = list(state.legal_moves())
        self.visits = 0
        self.wins = 0.0

    def ucb1_score(self, exploration: float) -> float:
        return self.wins / self.visits + exploration * math.sqrt(2 * math.log(self.parent.visits) / self.visits)

    def select_child(self, exploration: float) -> "Node":
        return max(self.children, key=lambda child: child.ucb1_score(exploration))

    def is_fully_expanded(self) -> bool:
        return len(self.untried_moves) == 0


def mcts_search(root_state, iterations: int = 1000, exploration: float = math.sqrt(2), rng: random.Random | None = None):
    """Returns the move from `root_state` that received the most
    visits after `iterations` simulated playouts."""
    if root_state.is_terminal():
        raise ValueError("cannot search from a terminal state")

    rng = rng if rng is not None else random.Random()
    root = Node(root_state)

    for _ in range(iterations):
        node = root
        state = root_state

        while node.is_fully_expanded() and node.children:
            node = node.select_child(exploration)
            state = node.state

        if node.untried_moves:
            move = node.untried_moves.pop(rng.randrange(len(node.untried_moves)))
            state = state.apply_move(move)
            child = Node(state, parent=node, move=move)
            node.children.append(child)
            node = child

        rollout_state = state
        while not rollout_state.is_terminal():
            moves = rollout_state.legal_moves()
            rollout_state = rollout_state.apply_move(moves[rng.randrange(len(moves))])
        winner = rollout_state.winner()

        while node is not None:
            node.visits += 1
            if node.player_just_moved is not None:
                if winner is None:
                    node.wins += 0.5
                elif winner == node.player_just_moved:
                    node.wins += 1.0
            node = node.parent

    best_child = max(root.children, key=lambda child: child.visits)
    return best_child.move
