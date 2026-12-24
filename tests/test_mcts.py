import random

import pytest

from monte_carlo_tree_search_impl import mcts_search, TicTacToeState


class TestMctsOnTicTacToe:
    def test_rejects_a_terminal_state(self):
        board = (1, 1, 1, -1, -1, 0, 0, 0, 0)
        state = TicTacToeState(board, player=-1)
        with pytest.raises(ValueError):
            mcts_search(state, iterations=10)

    def test_finds_an_immediate_winning_move(self):
        board = (1, 1, 0, -1, -1, 0, 0, 0, 0)
        state = TicTacToeState(board, player=1)
        move = mcts_search(state, iterations=800, rng=random.Random(0))
        assert move == 2

    def test_blocks_an_immediate_loss(self):
        board = (1, -1, -1, 0, 1, -1, 0, 0, 0)
        state = TicTacToeState(board, player=1)
        move = mcts_search(state, iterations=1500, rng=random.Random(1))
        assert move == 8

    def test_returns_a_legal_move_on_an_empty_board(self):
        state = TicTacToeState()
        move = mcts_search(state, iterations=200, rng=random.Random(2))
        assert move in range(9)

    def test_a_full_self_play_game_always_terminates(self):
        """The core correctness property: the search loop (and the
        underlying game's rules) must never get stuck - every
        self-played game reaches a terminal state within the board
        size's move limit."""
        state = TicTacToeState()
        rng = random.Random(3)
        moves_played = 0
        while not state.is_terminal() and moves_played < 9:
            move = mcts_search(state, iterations=100, rng=rng)
            assert move in state.legal_moves()
            state = state.apply_move(move)
            moves_played += 1
        assert state.is_terminal()

    def test_more_iterations_never_breaks_correctness(self):
        """A forced-win position must still be found correctly
        with a much larger iteration budget - more search should
        never make a clearly correct answer wrong."""
        board = (1, 1, 0, -1, -1, 0, 0, 0, 0)
        state = TicTacToeState(board, player=1)
        move = mcts_search(state, iterations=3000, rng=random.Random(4))
        assert move == 2


class TestTicTacToeState:
    def test_detects_a_row_win(self):
        board = (1, 1, 1, 0, 0, 0, 0, 0, 0)
        state = TicTacToeState(board, player=-1)
        assert state.is_terminal()
        assert state.winner() == 1

    def test_detects_a_draw(self):
        board = (1, -1, 1, 1, -1, -1, -1, 1, 1)
        state = TicTacToeState(board, player=1)
        assert state.is_terminal()
        assert state.winner() is None

    def test_apply_move_does_not_mutate_the_original_state(self):
        state = TicTacToeState()
        new_state = state.apply_move(4)
        assert state.board == (0,) * 9
        assert new_state.board[4] == 1
        assert new_state.player == -1

    def test_legal_moves_shrink_as_the_board_fills(self):
        state = TicTacToeState()
        assert len(state.legal_moves()) == 9
        state = state.apply_move(0)
        assert len(state.legal_moves()) == 8
