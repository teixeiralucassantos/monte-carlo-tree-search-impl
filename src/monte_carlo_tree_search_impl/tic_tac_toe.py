"""A minimal Tic-Tac-Toe state implementing the small interface
`mcts_search` expects - used purely as a known, fully-understood
game to exercise the search against, not as this package's
deliverable."""

from __future__ import annotations

__all__ = ["TicTacToeState"]

_LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


class TicTacToeState:
    def __init__(self, board: tuple = (0,) * 9, player: int = 1) -> None:
        self.board = board
        self.player = player

    def current_player(self) -> int:
        return self.player

    def legal_moves(self) -> list:
        return [i for i, v in enumerate(self.board) if v == 0]

    def apply_move(self, move: int) -> "TicTacToeState":
        new_board = list(self.board)
        new_board[move] = self.player
        return TicTacToeState(tuple(new_board), -self.player)

    def _line_winner(self):
        for a, b, c in _LINES:
            if self.board[a] != 0 and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return None

    def is_terminal(self) -> bool:
        return self._line_winner() is not None or all(v != 0 for v in self.board)

    def winner(self):
        return self._line_winner()

    def __str__(self) -> str:
        symbols = {0: ".", 1: "X", -1: "O"}
        rows = ["".join(symbols[v] for v in self.board[i : i + 3]) for i in range(0, 9, 3)]
        return "\n".join(rows)
