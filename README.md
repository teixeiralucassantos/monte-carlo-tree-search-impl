# monte-carlo-tree-search-impl

Monte Carlo tree search (MCTS) with UCB1 - built entirely from
scratch - a game-tree search that, unlike minimax, never needs a
hand-written position evaluator: it estimates how good a move is
purely by playing many random games out to the end and seeing who
tends to win.

## Decisions worth knowing

- **Four phases, repeated many times**: selection descends through
  already-explored nodes via the highest UCB1 score; expansion
  adds one new child once an under-explored node is reached;
  simulation plays uniformly random moves to a terminal state;
  backpropagation credits every ancestor with the outcome, from
  the perspective of whichever player made the move into it.
- **UCB1 balances exploitation and exploration**: a child's score
  is `wins/visits + C * sqrt(2*ln(parent.visits)/visits)` - the
  first term favors moves that have won often, the second grows
  for under-tried children, so the search doesn't fixate on
  whichever move got lucky early.
- **Any two-player game fits, via one small interface**:
  `mcts_search` only calls `current_player()`, `legal_moves()`,
  `apply_move(move)` (returning a new state, never mutating),
  `is_terminal()` and `winner()` - it never looks at a board
  directly. The included `TicTacToeState` is a fixture for
  exercising the search against a known game, not the deliverable.

## Usage

```python
from monte_carlo_tree_search_impl import mcts_search, TicTacToeState

state = TicTacToeState()
move = mcts_search(state, iterations=1000)
state = state.apply_move(move)
```

## Tests

`pytest` (10 tests, including forced-win and forced-block tactical
positions and a full self-play game) plus an end-to-end demo: a
complete MCTS-vs-MCTS game (confirming X never loses a well-played
Tic-Tac-Toe game, a known property of the game) and both tactical
scenarios re-checked with larger search budgets.

- `test_a_full_self_play_game_always_terminates` is the strongest
  available correctness check on the search loop and the
  underlying game rules together - every self-played game must
  reach a terminal state within the board's move limit.

## Known limitations

- The included game fixture is Tic-Tac-Toe only; no other game
  implementations are provided, though any game satisfying the
  five-method interface works unmodified.
- Rollouts are uniformly random, not guided by any heuristic -
  this is the classic "flat" MCTS, not an enhanced variant with
  rollout policies or neural-network-guided priors.
