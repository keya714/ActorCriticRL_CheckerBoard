import numpy as np
import gymnasium
from gymnasium.spaces import Box, Dict, Discrete
from pettingzoo import AECEnv
from pettingzoo.utils import wrappers
from pettingzoo.utils.agent_selector import agent_selector

EMPTY = 0
P1_MAN = 1   # Moves down (+ row)
P1_KING = 2
P2_MAN = 3   # Moves up (- row)
P2_KING = 4

def env(render_mode=None):
    """
    The env function wraps the environment in standard PettingZoo wrappers.
    """
    internal_env = RawEnv(render_mode=render_mode)
    internal_env = wrappers.TerminateIllegalWrapper(internal_env, illegal_reward=-1)
    internal_env = wrappers.AssertOutOfBoundsWrapper(internal_env)
    internal_env = wrappers.OrderEnforcingWrapper(internal_env)
    return internal_env

class RawEnv(AECEnv):
    metadata = {
        "render_modes": ["ansi", "human"],
        "name": "custom_checkers_v0",
        "is_parallelizable": False,
    }

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.board_size = 6
        self.num_squares = self.board_size * self.board_size
        self.possible_agents = ["player_1", "player_2"]
        self.agents = self.possible_agents[:]
        
        # 1296 possible moves (36 start * 36 end)
        self.action_spaces = {
            agent: Discrete(self.num_squares * self.num_squares) 
            for agent in self.possible_agents
        }
        
        self.observation_spaces = {
            agent: Dict({
                "observation": Box(low=0, high=1, shape=(4, 6, 6), dtype=np.int8),
                "action_mask": Box(low=0, high=1, shape=(self.num_squares * self.num_squares,), dtype=np.int8)
            })
            for agent in self.possible_agents
        }
        
    def observation_space(self, agent):
        return self.observation_spaces[agent]
        
    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.rewards = {agent: 0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self.state = {agent: None for agent in self.agents}
        
        # Board setup: 6x6 grid
        self.board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        
        # Player 1 takes top 2 rows on dark squares ((r+c)%2 == 1)
        for r in range(2):
            for c in range(self.board_size):
                if (r + c) % 2 == 1:
                    self.board[r, c] = P1_MAN
                    
        # Player 2 takes bottom 2 rows on dark squares
        for r in range(4, 6):
            for c in range(self.board_size):
                if (r + c) % 2 == 1:
                    self.board[r, c] = P2_MAN
                    
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.next()
        
        self.steps = 0
        self.jumping_piece = None  # Tracks piece if mid multi-jump
        
    def _is_p1(self, piece):
        return piece in (P1_MAN, P1_KING)
        
    def _is_p2(self, piece):
        return piece in (P2_MAN, P2_KING)

    def _get_valid_moves(self, agent):
        """Returns list of valid actions for the given agent."""
        if agent == "player_1":
            my_pieces = (P1_MAN, P1_KING)
            opponent_pieces = (P2_MAN, P2_KING)
            directions = [(1, -1), (1, 1)] # Down
            king_directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        else:
            my_pieces = (P2_MAN, P2_KING)
            opponent_pieces = (P1_MAN, P1_KING)
            directions = [(-1, -1), (-1, 1)] # Up
            king_directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
            
        moves = []
        jumps = []
        
        for r in range(self.board_size):
            for c in range(self.board_size):
                piece = self.board[r, c]
                if piece not in my_pieces:
                    continue
                    
                # If mid multi-jump, only the jumping piece can move
                if self.jumping_piece is not None and self.jumping_piece != (r, c):
                    continue
                    
                dirs = king_directions if piece in (P1_KING, P2_KING) else directions
                
                for dr, dc in dirs:
                    # Normal move
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.board_size and 0 <= nc < self.board_size:
                        if self.board[nr, nc] == EMPTY and self.jumping_piece is None:
                            moves.append(((r, c), (nr, nc)))
                            
                    # Jump move
                    jr, jc = r + 2 * dr, c + 2 * dc
                    if 0 <= jr < self.board_size and 0 <= jc < self.board_size:
                        if self.board[nr, nc] in opponent_pieces and self.board[jr, jc] == EMPTY:
                            jumps.append(((r, c), (jr, jc)))
                            
        # Mandatory jump rule: if a jump is possible, only jumps are legal
        if len(jumps) > 0:
            return jumps
        return moves

    def observe(self, agent):
        # 4 Planes: P1_MAN, P1_KING, P2_MAN, P2_KING
        obs = np.zeros((4, self.board_size, self.board_size), dtype=np.int8)
        obs[0] = (self.board == P1_MAN).astype(np.int8)
        obs[1] = (self.board == P1_KING).astype(np.int8)
        obs[2] = (self.board == P2_MAN).astype(np.int8)
        obs[3] = (self.board == P2_KING).astype(np.int8)
        
        action_mask = np.zeros(self.num_squares * self.num_squares, dtype=np.int8)
        
        # Only populate mask if it's the agent's turn and not game over
        if agent == self.agent_selection and not (self.terminations[agent] or self.truncations[agent]):
            valid_moves = self._get_valid_moves(agent)
            for (fr, fc), (tr, tc) in valid_moves:
                start_sq = fr * self.board_size + fc
                end_sq = tr * self.board_size + tc
                action_mask[start_sq * self.num_squares + end_sq] = 1
                
        return {"observation": obs, "action_mask": action_mask}

    def step(self, action):
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            self._was_dead_step(action)
            return

        agent = self.agent_selection
        self._clear_rewards()
        
        # Action is invalid if action_mask is 0 (violates rules)
        # However, PettingZoo handles illegal move termination via wrapper, but we should assert
        action_mask = self.observe(agent)["action_mask"]
        if action_mask[action] == 0:
            raise ValueError(f"Agent {agent} took an illegal action: {action}.")
            
        start_sq = action // self.num_squares
        end_sq = action % self.num_squares
        
        r, c = start_sq // self.board_size, start_sq % self.board_size
        nr, nc = end_sq // self.board_size, end_sq % self.board_size
        
        # Move piece
        piece = self.board[r, c]
        self.board[r, c] = EMPTY
        
        # Check if king promotion
        made_king = False
        if agent == "player_1" and nr == self.board_size - 1 and piece == P1_MAN:
            piece = P1_KING
            made_king = True
        elif agent == "player_2" and nr == 0 and piece == P2_MAN:
            piece = P2_KING
            made_king = True
            
        self.board[nr, nc] = piece
        
        # Check if it was a jump
        jumped = False
        if abs(nr - r) == 2:
            jumped = True
            jr = (r + nr) // 2
            jc = (c + nc) // 2
            self.board[jr, jc] = EMPTY
            
        # Handle multi-jump
        next_agent_turn = True
        if jumped and not made_king:
            # Check if this piece can jump again
            self.jumping_piece = (nr, nc)
            valid_moves = self._get_valid_moves(agent)
            if len(valid_moves) > 0 and abs(valid_moves[0][0][0] - valid_moves[0][1][0]) == 2:
                # Still has jumps with this piece
                next_agent_turn = False
            else:
                self.jumping_piece = None
        else:
            self.jumping_piece = None
            
        self.steps += 1
        
        # Check end game conditions for the *next* agent
        # We need to peek at the next agent's moves without advancing the selector.
        next_agent_to_check = "player_2" if agent == "player_1" else "player_1"
        
        p1_pieces = np.sum((self.board == P1_MAN) | (self.board == P1_KING))
        p2_pieces = np.sum((self.board == P2_MAN) | (self.board == P2_KING))
        
        next_moves = self._get_valid_moves(next_agent_to_check)
        
        if p1_pieces == 0 or (next_agent_to_check == "player_1" and len(next_moves) == 0):
            self.rewards["player_2"] += 1
            self.rewards["player_1"] -= 1
            self.terminations = {a: True for a in self.agents}
        elif p2_pieces == 0 or (next_agent_to_check == "player_2" and len(next_moves) == 0):
            self.rewards["player_1"] += 1
            self.rewards["player_2"] -= 1
            self.terminations = {a: True for a in self.agents}
        elif self.steps >= 200:
            self.truncations = {a: True for a in self.agents}

        self._accumulate_rewards()

        if next_agent_turn:
            self.agent_selection = self._agent_selector.next()
            
        # Optional: if terminated, ensure we advance to next agent so they can receive dead step
        # But AECEnv wrapper handles this usually... Wait, if terminations happened, we should just let agent_selector.next() happen once.
        # Actually PettingZoo handles it.

    def render(self):
        if self.render_mode is None:
            gymnasium.logger.warn("You are calling render method without specifying any render mode.")
            return

        symbols = {
            EMPTY: ".",
            P1_MAN: "o",
            P1_KING: "O",
            P2_MAN: "x",
            P2_KING: "X"
        }
        
        print("\n  0 1 2 3 4 5")
        for r in range(self.board_size):
            row_str = f"{r} "
            for c in range(self.board_size):
                row_str += symbols[self.board[r, c]] + " "
            print(row_str)
        print()
