from typing import Dict, List, Tuple
from collections import deque
import math
import random

from game_env import GameEnv
from game_state import GameState

"""
solution.py

This file is a template you should use to implement your solution.

You should implement each of the method stubs below. You may add additional methods and/or classes to this file if you 
wish. You may also create additional source files and import to this file if you wish.

COMP3702 Assignment 2 "Cheese Hunter" Support Code, 2025
"""


class Solver:

    def __init__(self, game_env: GameEnv):
        #
        #
        # TODO: Define any class instance variables you require (e.g. dictionary mapping state to VI value) here.
        #
        #

        self.game_env: GameEnv = game_env

        # Shared caches
        self.states: List[GameState] = []                     # reachable states
        self.state_set: set[GameState] = set()
        self.valid_actions_cache: Dict[GameState, List[str]] = {}
        self.outcome_cache: Dict[Tuple[GameState, str], List[Tuple[float, GameState, float]]] = {}
        self.state_order: List[GameState] = []
        
        # VI storage
        self.V: Dict[GameState, float] = {}
        self.V_prev: Dict[GameState, float] = {}
        self.V_converged: bool = False
        self.V_policy: Dict[GameState, str] = {}
        self.vi_last_delta: float = math.inf

        # PI storage
        self.P_pi: Dict[GameState, str] = {}                  # current policy
        self.V_pi: Dict[GameState, float] = {}                # values under current policy
        self.PI_converged: bool = False

        # ---- Q-learning ----
        self.ql_iterations = 0
        self.ql_epsilon = None

    @staticmethod
    def get_student_number():
        """Please enter your student number as a return string to this method."""
        return "48996066"

    @staticmethod
    def get_testcases():
        """
        Select which testcases you wish the autograder to test you on.
        The autograder will not run any excluded testcases.
        e.g. [1, 4, 5] will only run testcases 1, 4, and 5, excluding, 2 and 3.
        :return: a list containing which testcase numbers to run (testcases in 1-5).
        """
        return [1, 2, 3, 4, 5]
        

    @staticmethod
    def get_solution():
        """
        Select which solution you wish the autograder to run, VI (Value Iteration), PI (Policy Iteration),
        and/or QL (Q-Learning). The autograder will only run the specified solution methods.
        :return: a list of strings containing which search methods to run ("value_iteration" to  run VI,
        "policy_iteration" to run PI, and "q-learning" to run QL).
        """
        #return ["value_iteration", "policy_iteration", "q-learning"]
        return ["value_iteration", "policy_iteration"]

    # === Value Iteration ==============================================================================================

    def vi_initialise(self):
        self._bfs_reachable_states()

        # ---- build reverse graph once ----
        rev = {s: [] for s in self.states}
        for s in self.states:
            if self._is_terminal(s):
                continue
            for a in self._valid_actions(s):
                for p, ns, _ in self._neighbors_outcomes(s, a):
                    if p > 0 and ns in rev:
                        rev[ns].append(s)

        # ---- multi-source BFS from solved states ----
        from collections import deque
        INF = 10**9
        dist = {s: INF for s in self.states}
        q = deque()
        for s in self.states:
            if self.game_env.is_solved(s):
                dist[s] = 0
                q.append(s)
        while q:
            t = q.popleft()
            for prev in rev[t]:
                if dist[prev] > dist[t] + 1:
                    dist[prev] = dist[t] + 1
                    q.append(prev)

        # states not connected to goal at the end (maintain stable order)
        self.state_order = sorted(
            self.states,
            key=lambda s: (dist[s], 0 if dist[s] < INF else 1)
        )

        # initialize values/policy
        self.V = {s: 0.0 for s in self.states}
        self.V_policy = {s: None for s in self.states}
        self.V_prev = self.V.copy()
        self.V_converged = False
        self.vi_last_delta = math.inf

    def vi_is_converged(self):
        """
        Check if Value Iteration has reached convergence.
        :return: True if converged, False otherwise
        """
        #
        # TODO: Implement code to check if Value Iteration has reached convergence here.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        return self.V_converged

    def _q_value(self, s: GameState, a: str, Vref: Dict[GameState, float]) -> float:
        g = self.game_env
        total = 0.0
        for p, ns, r in self._neighbors_outcomes(s, a):
            total += p * (r + g.gamma * Vref.get(ns, 0.0))
        return total
    
    def vi_iteration(self):
        """
        Perform a single iteration of Value Iteration (i.e. loop over the state space once).
        """
        #
        # TODO: Implement code to perform a single iteration of Value Iteration here.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        gamma = self.game_env.gamma
        eps = self.game_env.epsilon

        max_delta = 0.0

        # in-place update (Gauss-Seidel), sorted by Manhattan distance to goal
        for s in self.state_order:
            if self._is_terminal(s):
                new_v = 0.0
                self.V_policy[s] = None
            else:
                acts = self._valid_actions(s)
                if not acts:
                    new_v = 0.0
                    self.V_policy[s] = None
                else:
                    # --- stable tie handling: old policy action first, otherwise use earliest lexicographical order ---
                    TIE_TOL = 1e-12

                    # use old action as baseline (if exists and still valid)
                    best_a = self.V_policy.get(s, None)
                    if best_a not in acts:
                        best_a = None

                    # calculate baseline Q
                    if best_a is not None:
                        best_q = 0.0
                        for p, ns, r in self._neighbors_outcomes(s, best_a):
                            best_q += p * (r + gamma * self.V.get(ns, 0.0))
                    else:
                        best_q = -math.inf

                    # try other actions; only switch if q > best_q + TIE_TOL
                    for a in acts:
                        if a == best_a:
                            continue
                        q = 0.0
                        for p, ns, r in self._neighbors_outcomes(s, a):
                            q += p * (r + gamma * self.V.get(ns, 0.0))

                        if q > best_q + TIE_TOL or (abs(q - best_q) <= TIE_TOL and (best_a is None or a < best_a)):
                            best_q, best_a = q, a

                    new_v = best_q
                    self.V_policy[s] = best_a

            d = abs(new_v - self.V.get(s, 0.0))
            if d > max_delta:
                max_delta = d
            self.V[s] = new_v

        self.vi_last_delta = max_delta
        self.V_converged = (max_delta < eps)

    def vi_plan_offline(self):
        """
        Plan using Value Iteration.
        """
        # !!! In order to ensure compatibility with tester, you should not modify this method !!!
        self.vi_initialise()
        while True:
            self.vi_iteration()

            # NOTE: vi_iteration is always called before vi_is_converged
            if self.vi_is_converged():
                break

    def vi_get_state_value(self, state: GameState):
        """
        Retrieve V(s) for the given state.
        :param state: the current state
        :return: V(s)
        """
        #
        # TODO: Implement code to return the value V(s) for the given state (based on your stored VI values) here. If a
        #  value for V(s) has not yet been computed, this function should return 0.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        return self.V.get(state, 0.0)

    def vi_select_action(self, state: GameState):
        # use cached policy
        a = self.V_policy.get(state, None)
        if a is not None:
            return a

        # fallback: when encountering unknown/uncovered state during online execution, select the best legal action based on V
        acts = self._valid_actions(state)
        if not acts:
            return None
        gamma = self.game_env.gamma
        best_q, best_a = -math.inf, None
        for act in acts:
            q = 0.0
            for p, ns, r in self._neighbors_outcomes(state, act):
                q += p * (r + gamma * self.V.get(ns, 0.0))
            if q > best_q:
                best_q, best_a = q, act
        return best_a

    # === Policy Iteration =============================================================================================

    def pi_initialise(self):
        self._bfs_reachable_states()

        # if VI has been run, use VI's V as warm-start (closer to optimal)
        use_vi_seed = bool(self.V)

        self.V_pi = {s: 0.0 for s in self.states}
        self.P_pi = {}

        gamma = self.game_env.gamma

        for s in self.states:
            if self._is_terminal(s):
                self.P_pi[s] = None
                self.V_pi[s] = 0.0
                continue

            acts = self._valid_actions(s)
            if not acts:
                self.P_pi[s] = None
                self.V_pi[s] = 0.0
                continue

            # tie-break fixed order
            acts_sorted = sorted(acts)

            if use_vi_seed:
                # do one-step greedy on V: argmax_a Σ_p [ p ( r + γ V(ns) ) ]
                best_a, best_q = None, -math.inf
                for a in acts_sorted:
                    q = 0.0
                    for p, ns, r in self._neighbors_outcomes(s, a):
                        q += p * (r + gamma * self.V.get(ns, 0.0))
                    if q > best_q:
                        best_q, best_a = q, a
                self.P_pi[s] = best_a
            else:
                # no VI: initialize with one-step expected reward (V=0)
                best_a, best_q = None, -math.inf
                for a in acts_sorted:
                    q = 0.0
                    for p, ns, r in self._neighbors_outcomes(s, a):
                        q += p * r
                    if q > best_q:
                        best_q, best_a = q, a
                self.P_pi[s] = best_a

        self.PI_converged = False

        # pre-build a convergence order, same as VI's Manhattan order for Gauss-Seidel
        try:
            gr, gc = self.game_env.goal_row, self.game_env.goal_col
            self._pi_state_order = sorted(self.states, key=lambda s: abs(s.row - gr) + abs(s.col - gc))
        except Exception:
            self._pi_state_order = list(self.states)

        # adaptive evaluation parameters (will be adjusted automatically in each round, no external change)
        self._pi_eval_min_sweeps = 10
        self._pi_eval_max_sweeps = max(50, len(self.states))  # adjust upper limit based on view size
        self._pi_eval_tol = max(1e-5, self.game_env.epsilon * 0.5)

    def pi_is_converged(self):
        return self.PI_converged

    def pi_iteration(self):
            """
            One outer iteration: (limited) policy evaluation + one policy improvement.
            This is Modified Policy Iteration with k-sweep evaluation for speed.
            """
            # 1) evaluate current policy
            self._policy_evaluation_adaptive()
            # 2) improve policy
            changed = self._policy_improvement()
            self.PI_converged = not changed

            if changed and self._pi_eval_max_sweeps < 5 * max(50, len(self.states)):
            self._pi_eval_max_sweeps = min(5 * max(50, len(self.states)),
                                        int(self._pi_eval_max_sweeps * 1.5))
            # also increase min_sweeps slightly, but not too fast
            self._pi_eval_min_sweeps = min(self._pi_eval_min_sweeps + 2, self._pi_eval_max_sweeps // 2)
    
    def _policy_evaluation_adaptive(self):
        """Gauss-Seidel + goal-oriented sorting + adaptive stopping."""
        g = self.game_env
        V = self.V_pi
        Ppi = self.P_pi
        gamma = g.gamma

        tol = self._pi_eval_tol
        max_sweeps = self._pi_eval_max_sweeps
        min_sweeps = self._pi_eval_min_sweeps

        sweeps = 0
        while True:
            sweeps += 1
            delta = 0.0
            for s in self._pi_state_order:
                old = V[s]
                a = Ppi.get(s)
                if a is None or self._is_terminal(s):
                    new_v = 0.0
                else:
                    total = 0.0
                    for p, ns, r in self._neighbors_outcomes(s, a):
                        total += p * (r + gamma * V.get(ns, 0.0))
                    new_v = total
                V[s] = new_v
                d = abs(old - new_v)
                if d > delta:
                    delta = d

            # first ensure at least min_sweeps; then stop early if delta < tol
            if sweeps >= min_sweeps and delta < tol:
                break
            if sweeps >= max_sweeps:
                break

    def _policy_improvement(self) -> bool:
        policy_changed = False
        tol = 1e-10  # slightly smaller than tol, reduce unnecessary switching

        for s in self.states:
            acts = self._valid_actions(s)
            if self._is_terminal(s) or not acts:
                if self.P_pi.get(s) is not None:
                    self.P_pi[s] = None
                    policy_changed = True
                continue

            # fixed tie-break order
            acts_sorted = sorted(acts)

            # old action first: if q difference is within tol, keep old action, avoid switching back and forth
            old_a = self.P_pi.get(s)
            best_a = old_a if old_a in acts_sorted else None
            best_q = -math.inf if best_a is None else self._q_value(s, best_a, self.V_pi)

            for a in acts_sorted:
                if a == old_a:
                    continue
                q = self._q_value(s, a, self.V_pi)
                if q > best_q + tol:
                    best_q, best_a = q, a

            if best_a != old_a:
                self.P_pi[s] = best_a
                policy_changed = True

        return policy_changed

    def pi_plan_offline(self):
        self.pi_initialise()
        while True:
            self.pi_iteration()
            if self.pi_is_converged():
                break
    
    def pi_select_action(self, state: GameState):
        a = self.P_pi.get(state, None)
        if a is not None:
            return a
        # Fallback: when encountering unknown/uncovered state during online execution, select the best legal action based on V_pi
        acts = self._valid_actions(state)
        if not acts:
            return None
        best_a, best_q = None, -math.inf
        for act in acts:
            q = self._q_value(state, act, self.V_pi)
            if q > best_q:
                best_q, best_a = q, act
        return best_a


    # === Helpers for VI,PI==============================================================================================

    def _is_terminal(self, s: GameState) -> bool:
            return self.game_env.is_game_over(s) or self.game_env.is_solved(s)

    def _is_action_valid(self, s: GameState, a: str) -> bool:
        """Reimplement the "preconditions" part of perform_action to avoid randomization.
        Only use map to determine (same logic as env.perform_action)."""
        if self._is_terminal(s):
            return False
        r, c = s.row, s.col
        grid = self.game_env.grid_data
        stand = grid[r + 1][c] if 0 <= r + 1 < self.game_env.n_rows else GameEnv.SOLID_TILE

        if a in {GameEnv.WALK_LEFT, GameEnv.WALK_RIGHT, GameEnv.JUMP}:
            return stand in {GameEnv.TRAPDOOR, GameEnv.SOLID_TILE, GameEnv.LADDER_TILE}
        if a == GameEnv.CLIMB:
            return grid[r][c] == GameEnv.LADDER_TILE
        # DROP
        return stand in {GameEnv.AIR_TILE, GameEnv.LADDER_TILE, GameEnv.TRAPDOOR, GameEnv.CHEESE_TRAP}

    def _valid_actions(self, s: GameState) -> List[str]:
        if s in self.valid_actions_cache:
            return self.valid_actions_cache[s]
        acts = [a for a in self.game_env.ACTIONS if self._is_action_valid(s, a)]
        self.valid_actions_cache[s] = acts
        return acts

    def _neighbors_outcomes(self, s: GameState, a: str) -> List[Tuple[float, GameState, float]]:
        """Parse all random branches of perform_action, return [(p, s', r)]. Use apply_movement to get s' and collision/death."""
        key = (s, a)
        if key in self.outcome_cache:
            return self.outcome_cache[key]

        g = self.game_env
        r, c = s.row, s.col
        grid = g.grid_data
        stand = grid[r + 1][c] if 0 <= r + 1 < g.n_rows else GameEnv.SOLID_TILE

        # basic actions (movement, direction) branches and their probabilities
        branches: List[Tuple[float, Tuple[int, int], Tuple[int, int], bool]] = []  # (p, movement(row,col), dir(dr,dc), trapdoor_open)

        # helper: convert movement to next_state and reward
        def mv_to_outcome(prob: float, movement: Tuple[int, int], direction: Tuple[int, int], trapdoor_open: bool):
            collision, game_over, ns = g.apply_movement(s, movement, direction, trapdoor_open)
            reward = -g.ACTION_COST[a]
            if game_over:
                reward -= g.game_over_penalty
            elif collision:
                reward -= g.collision_penalty
            return prob, ns, reward

        if a in {GameEnv.WALK_LEFT, GameEnv.WALK_RIGHT}:
            # direction (left/right)
            dir_h = (0, -1) if a == GameEnv.WALK_LEFT else (0, 1)
            # when standing on trapdoor or ladder, "cover" horizontal walking branches
            if stand == GameEnv.TRAPDOOR:
                # drop one step with trapdoor_prob
                p_open = g.trapdoor_prob
                if p_open > 0:
                    branches.append((p_open, (1, 0), (1, 0), True))
                base = 1 - p_open
                if base > 0:
                    for step, p in enumerate(g.walking_probs):  # 0,1,2 steps
                        if p > 0:
                            branches.append((base * p, (0, step), dir_h, False))
            elif stand == GameEnv.LADDER_TILE:
                p_fall = g.ladder_fall_prob
                if p_fall > 0:
                    branches.append((p_fall, (2, 0), (1, 0), False))
                base = 1 - p_fall
                if base > 0:
                    for step, p in enumerate(g.walking_probs):
                        if p > 0:
                            branches.append((base * p, (0, step), dir_h, False))
            else:
                for step, p in enumerate(g.walking_probs):
                    if p > 0:
                        branches.append((p, (0, step), dir_h, False))

        elif a == GameEnv.JUMP:
            # jump up 1 or 2; but standing on trapdoor may directly drop 1
            if stand == GameEnv.TRAPDOOR:
                p_open = g.trapdoor_prob
                if p_open > 0:
                    branches.append((p_open, (1, 0), (1, 0), True))  # drop 1
                base = 1 - p_open
                if base > 0:
                    # up 2 with jump_prob; up 1 with 1 - jump_prob
                    if g.jump_prob > 0:
                        branches.append((base * g.jump_prob, (2, 0), (-1, 0), False))
                    if (1 - g.jump_prob) > 0:
                        branches.append((base * (1 - g.jump_prob), (1, 0), (-1, 0), False))
            else:
                if g.jump_prob > 0:
                    branches.append((g.jump_prob, (2, 0), (-1, 0), False))
                if (1 - g.jump_prob) > 0:
                    branches.append(((1 - g.jump_prob), (1, 0), (-1, 0), False))

        elif a == GameEnv.CLIMB:
            # on ladder: up 1, or drop 2 with probability (including "standing on ground and climbing but dropping" collision handled by apply_movement)
            p_fall = g.ladder_fall_prob
            if p_fall > 0:
                branches.append((p_fall, (2, 0), (1, 0), False))   # drop 2
            base = 1 - p_fall
            if base > 0:
                branches.append((base, (1, 0), (-1, 0), False))    # up 1

        else:  # DROP
            if grid[r][c] == GameEnv.LADDER_TILE:
                p_fall = g.ladder_fall_prob
                if p_fall > 0:
                    branches.append((p_fall, (2, 0), (1, 0), False))
                base = 1 - p_fall
                if base > 0:
                    branches.append((base, (1, 0), (1, 0), False))
            else:
                branches.append((1.0, (1, 0), (1, 0), False))

        # aggregate to (p, s', r), and merge same s' probabilities/expected rewards
        agg: Dict[GameState, Tuple[float, float]] = {}
        for p, mv, d, open_flag in branches:
            if p <= 0:
                continue
            prob, ns, rw = mv_to_outcome(p, mv, d, open_flag)
            if ns in agg:
                P, ER = agg[ns]
                # note: reward is expected value => probability weighted
                agg[ns] = (P + prob, ER + rw)
            else:
                agg[ns] = (prob, rw)

        outcomes = [(P, ns, ER / P if P > 0 else 0.0) for ns, (P, ER) in agg.items()]
        self.outcome_cache[key] = outcomes
        return outcomes

    def _bfs_reachable_states(self):
        """From initial state, collect all reachable states through all valid actions and their random successors."""
        init = self.game_env.get_init_state()
        q = deque([init])
        seen = {init}
        while q:
            s = q.popleft()
            # terminal states not expanded
            if self._is_terminal(s):
                continue
            for a in self._valid_actions(s):
                for p, ns, r in self._neighbors_outcomes(s, a):
                    if ns not in seen:
                        seen.add(ns)
                        q.append(ns)
        self.states = list(seen)
        self.state_set = seen

    # === Q-Learning =============================================================================================

    def ql_initialise(self):
        """
        Initialise any variables required before the start of Q-Learning.
        """
        #
        # TODO: Implement any initialisation for Q-Learning (e.g. building a list of states) here. You should not
        #         #  perform q-learning in this method.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        pass

    def ql_iteration(self):
        """
        Perform a single iteration of Q-Learning (i.e. begin from init_state and run one episode, i.e. till the agent
        reaches a terminal state).
        """
        #
        # TODO: Implement code to perform a single iteration of Q-Learning here.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        # You should also perform "self.ql_iterations += 1" at the start of an iteration and "self.ql_epsilon_decay()"
        # at the end of an iteration.
        #
        self.ql_iterations += 1
        self.ql_epsilon_decay()

    def ql_epsilon_decay(self):
        """
        Decay the epsilon-greedy value for Q-Learning to choose between exploration vs exploitation.
        """
        self.ql_epsilon = max(
            self.game_env.ql_epsilon_end,
            self.game_env.ql_epsilon_start
            * (self.game_env.ql_epsilon_decay**self.ql_iterations),
        )

    def ql_plan_offline(self):
        """
        Plan using Q-Learning.
        """
        # !!! In order to ensure compatibility with tester, you should not modify this method !!!
        self.ql_initialise()
        while True:
            self.ql_iteration()

    def ql_select_action(self, state: GameState):
        """
        Retrieve the optimal action for the given state (based on values computed by Q-Learning).
        :param state: the current state
        :return: optimal action for the given state (element of GameEnv.ACTIONS)
        """
        #
        # TODO: Implement code to return the optimal action for the given state (based on your stored QL policy) here.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        pass

    def ql_get_state_action_value(self, state: GameState, action: str):
        """
        Retrieve the Q-value for a given state-action pair.
        :param state: the current state
        :param action: the current action
        """
        #
        # TODO: Implement code to return the Q-value for a given state-action pair (based on the learned Q-values) here.
        #
        # In order to ensure compatibility with tester, you should avoid adding additional arguments to this function.
        #
        pass

    # === Helper Methods ===============================================================================================
    #
    #
    # TODO: Add any additional methods here
    #
    #


