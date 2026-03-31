# pyright: ignore

import functools

import numpy as np
from gymnasium import spaces

from pettingzoo import AECEnv
from pettingzoo.utils import wrappers
from pettingzoo.utils.agent_selector import AgentSelector

# All 18 dark (playable) squares on a 6x6 board: (row+col) % 2 == 1
DARK_SQUARES = [(r, c) for r in range(6) for c in range(6) if (r + c) % 2 == 1]

# Map flat index (r*6+c) → position in DARK_SQUARES list
DARK_SQ_TO_IDX = {r * 6 + c: i for i, (r, c) in enumerate(DARK_SQUARES)}

def _build_actions():
    actions = []
    directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for i, (r, c) in enumerate(DARK_SQUARES):
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 6 and 0 <= nc < 6:
                j = DARK_SQ_TO_IDX.get(nr * 6 + nc)
                if j is not None:
                    actions.append((i, j))
            nr2, nc2 = r + 2 * dr, c + 2 * dc
            if 0 <= nr2 < 6 and 0 <= nc2 < 6:
                j2 = DARK_SQ_TO_IDX.get(nr2 * 6 + nc2)
                if j2 is not None:
                    actions.append((i, j2))
    seen = set()
    unique = []
    for a in actions:
        if a not in seen:
            seen.add(a)
            unique.append(a)
    return unique

ALL_ACTIONS = _build_actions()
ACTION_LOOKUP = {pair: i for i, pair in enumerate(ALL_ACTIONS)}
NUM_ACTIONS = len(ALL_ACTIONS)


def env(**kwargs):
    """Wrap raw_env with standard PettingZoo wrappers."""
    base = raw_env(**kwargs)
    base = wrappers.TerminateIllegalWrapper(base, illegal_reward=-1)
    base = wrappers.AssertOutOfBoundsWrapper(base)
    base = wrappers.OrderEnforcingWrapper(base)
    return base



class raw_env(AECEnv):
    metadata = {
        "name": "mycheckersenv_v0",
        "is_parallelizable": False,
        "render_modes": ["human", "ansi"],
    }

    def __init__(self, render_mode=None, max_cycles=500):
        super().__init__()

        self.render_mode = render_mode
        self.max_cycles = max_cycles

        self.possible_agents = ["player_0", "player_1"]
        self.agents = []

        self._board = None
        self.num_moves = 0

        self._chain_jump_piece = None
        self._forced_captures = []

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Dict({
            "observation": spaces.Box(low=0, high=4, shape=(37,), dtype=np.int8),
            "action_mask": spaces.Box(low=0, high=1, shape=(NUM_ACTIONS,), dtype=np.int8),
        })

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(NUM_ACTIONS)

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)

        self.agents = self.possible_agents[:]
        self._agent_selector = AgentSelector(self.agents)
        self.agent_selection = self._agent_selector.reset()

        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}

        self.num_moves = 0
        self._chain_jump_piece = None
        self._forced_captures = []

        self._init_board()

        if self.render_mode == "human":
            self.render()

    def observe(self, agent):
        board_flat = self._board.flatten().astype(np.int8)
        turn = np.int8(0 if agent == "player_0" else 1)
        observation = np.append(board_flat, turn)
        action_mask = self._compute_action_mask(agent)
        return {"observation": observation, "action_mask": action_mask}

    def step(self, action):
        agent = self.agent_selection

        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        self._clear_rewards()

        from_dark_idx, to_dark_idx = ALL_ACTIONS[action]
        is_jump = self._is_jump(from_dark_idx, to_dark_idx)

        self._apply_move(from_dark_idx, to_dark_idx)
        self.num_moves += 1

        if is_jump:
            just_kinged = self._check_kinging(to_dark_idx, agent)
            if not just_kinged:
                chain_moves = self._get_legal_moves(agent, from_dark_idx=to_dark_idx)
                chain_jumps = [m for m in chain_moves if self._is_jump(m[0], m[1])]
                if chain_jumps:
                    self._chain_jump_piece = to_dark_idx
                    self._forced_captures = [
                        ACTION_LOOKUP[(f, t)] for f, t in chain_jumps
                        if (f, t) in ACTION_LOOKUP
                    ]
                    self._accumulate_rewards()
                    if self.render_mode == "human":
                        self.render()
                    return
            self._chain_jump_piece = None
            self._forced_captures = []
        else:
            self._check_kinging(to_dark_idx, agent)
            self._chain_jump_piece = None
            self._forced_captures = []

        self._check_game_over()

        if self.num_moves >= self.max_cycles:
            for a in self.agents:
                self.truncations[a] = True

        self._accumulate_rewards()
        self.agent_selection = self._agent_selector.next()

        if self.render_mode == "human":
            self.render()

    def render(self):
        symbols = {0: ".", 1: "o", 2: "x", 3: "O", 4: "X"}
        lines = []
        lines.append("  0 1 2 3 4 5")
        for r in range(6):
            row_str = f"{r} "
            for c in range(6):
                row_str += symbols[self._board[r, c]] + " "
            lines.append(row_str)
        board_str = "\n".join(lines) + "\n"

        if self.render_mode == "human":
            print(board_str)
        elif self.render_mode == "ansi":
            return board_str

    def close(self):
        pass

    def _init_board(self):
        board = np.zeros((6, 6), dtype=np.int8)
        for r, c in DARK_SQUARES:
            if r <= 1:
                board[r, c] = 2
            elif r >= 4:
                board[r, c] = 1
        self._board = board

    def _get_legal_moves(self, agent, from_dark_idx=None):
        is_p0 = (agent == "player_0")
        own_pieces = {1, 3} if is_p0 else {2, 4}
        own_kings = {3} if is_p0 else {4}

        squares_to_check = []
        if from_dark_idx is not None:
            squares_to_check = [from_dark_idx]
        else:
            for i, (r, c) in enumerate(DARK_SQUARES):
                if self._board[r, c] in own_pieces:
                    squares_to_check.append(i)

        jump_actions = []
        step_actions = []

        for idx in squares_to_check:
            r, c = DARK_SQUARES[idx]
            cell = self._board[r, c]
            is_king = cell in own_kings

            forward_dr = -1 if is_p0 else 1
            dirs = [(-1, -1), (-1, 1), (1, -1), (1, 1)] if is_king else [
                (forward_dr, -1), (forward_dr, 1)
            ]

            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 6 and 0 <= nc < 6 and self._board[nr, nc] == 0:
                    j = DARK_SQ_TO_IDX.get(nr * 6 + nc)
                    if j is not None:
                        step_actions.append((idx, j))

                mid_r, mid_c = r + dr, c + dc
                nr2, nc2 = r + 2 * dr, c + 2 * dc
                if 0 <= mid_r < 6 and 0 <= mid_c < 6 and 0 <= nr2 < 6 and 0 <= nc2 < 6:
                    mid_cell = self._board[mid_r, mid_c]
                    opp_pieces = {2, 4} if is_p0 else {1, 3}
                    if mid_cell in opp_pieces and self._board[nr2, nc2] == 0:
                        j2 = DARK_SQ_TO_IDX.get(nr2 * 6 + nc2)
                        if j2 is not None:
                            jump_actions.append((idx, j2))

        if jump_actions:
            return jump_actions
        return step_actions

    def _is_jump(self, from_dark_idx, to_dark_idx):
        r1, c1 = DARK_SQUARES[from_dark_idx]
        r2, c2 = DARK_SQUARES[to_dark_idx]
        return abs(r2 - r1) == 2

    def _apply_move(self, from_dark_idx, to_dark_idx):
        r1, c1 = DARK_SQUARES[from_dark_idx]
        r2, c2 = DARK_SQUARES[to_dark_idx]

        piece = self._board[r1, c1]
        self._board[r1, c1] = 0
        self._board[r2, c2] = piece

        if abs(r2 - r1) == 2:
            mid_r = (r1 + r2) // 2
            mid_c = (c1 + c2) // 2
            self._board[mid_r, mid_c] = 0

    def _check_kinging(self, dark_idx, agent):
        r, c = DARK_SQUARES[dark_idx]
        cell = self._board[r, c]
        if agent == "player_0" and r == 0 and cell == 1:
            self._board[r, c] = 3
            return True
        if agent == "player_1" and r == 5 and cell == 2:
            self._board[r, c] = 4
            return True
        return False

    def _check_game_over(self):
        for agent in self.possible_agents:
            opponent = "player_1" if agent == "player_0" else "player_0"
            opp_pieces = {1, 3} if opponent == "player_0" else {2, 4}

            opp_has_pieces = any(
                self._board[r, c] in opp_pieces
                for r, c in DARK_SQUARES
            )
            opp_has_moves = bool(self._get_legal_moves(opponent))

            if not opp_has_pieces or not opp_has_moves:
                self.rewards[agent] = 1.0
                self.rewards[opponent] = -1.0
                self.terminations = {a: True for a in self.possible_agents}
                return

    def _compute_action_mask(self, agent):
        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)

        if agent != self.agent_selection:
            return mask
        if self.terminations.get(agent, False) or self.truncations.get(agent, False):
            return mask

        if self._chain_jump_piece is not None and self._forced_captures:
            for action_int in self._forced_captures:
                mask[action_int] = 1
            return mask

        legal = self._get_legal_moves(agent)
        for from_idx, to_idx in legal:
            key = (from_idx, to_idx)
            if key in ACTION_LOOKUP:
                mask[ACTION_LOOKUP[key]] = 1

        return mask
