"""
game_state.py

Reference state representation from the original Cheese Hunter environment scaffold.
"""


class GameState:
    """
    Instance of a Cheese Hunter state. row and col represent the current player position.

    The object is hashable so it can be used in deterministic policy evaluation.
    """

    def __init__(self, row, col):
        self.row = row
        self.col = col

    def __eq__(self, other):
        if not isinstance(other, GameState):
            return False
        return self.row == other.row and self.col == other.col

    def __hash__(self):
        return hash((self.row, self.col))

    def __repr__(self):
        return f'row: {self.row},\t\t col: {self.col}'

    def deepcopy(self):
        return GameState(self.row, self.col)
