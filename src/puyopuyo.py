"""
Puyo Puyo (simplified) for human play and AI experimentation.

Install:
    pip install pygame

Run:
    python puyopuyo.py

Run a local two-player match:
    python puyopuyo.py --versus

Controls:
    Left/Right : move pair
    Down       : soft drop
    Up / X     : rotate clockwise
    Z          : rotate counter-clockwise
    Space      : hard drop
    R          : restart
    Esc        : quit

AI interface:
    env = PuyoEnv(seed=123)
    observation = env.observe()
    reward, done, info = env.step(action)

Versus interface:
    match = PuyoVersusMatch(seed=123)
    observation, rewards, done, info = match.step(("drop", "drop"))

Actions: "left", "right", "down", "rotate_cw", "rotate_ccw", "drop", "wait"

The observation contains the board, active pair, and the next two pairs. The
game logic is independent of pygame, so it can also be used headlessly.
This is a compact Puyo-style implementation, not a frame-perfect clone:
fever mode and frame-perfect versus rules are intentionally omitted.
Versus matches convert each 70 points scored into one nuisance puyo. Attacks
cancel before the remaining nuisance puyos are dropped on the opponent.
"""
from __future__ import annotations

import argparse
import random
from collections import deque
from typing import Optional

# Board coordinates: x=0..5, y=0..11; y=0 is the top.
WIDTH, HEIGHT = 6, 12
COLORS = ("R", "G", "B", "Y")
GARBAGE = "X"
EMPTY = None

# Child-puyo offsets relative to the pivot for each orientation.
# 0=above, 1=right, 2=below, 3=left.
OFFSETS = ((0, -1), (1, 0), (0, 1), (-1, 0))
ACTIONS = ("left", "right", "down", "rotate_cw", "rotate_ccw", "drop", "wait")


class PuyoEnv:
    """Game state and rules. No pygame dependency."""

    def __init__(self, seed=None, animate=False):
        self.rng = random.Random(seed)
        self.animate = animate
        self.reset()

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng.seed(seed)
        self.board = [[None for _ in range(WIDTH)] for _ in range(HEIGHT)]
        self.score = 0
        self.chain = 0
        self.game_over = False
        self.pair_queue = deque(self._new_pair() for _ in range(3))
        self.current = None
        self.resolving = False
        self.clearing_group = []
        self.clear_timer = 0
        self.clear_delay = 350  # milliseconds
        self.spawn()
        return self.observe()

    def _new_pair(self):
        return (self.rng.choice(COLORS), self.rng.choice(COLORS))

    def _ensure_queue(self):
        while len(self.pair_queue) < 3:
            self.pair_queue.append(self._new_pair())

    def spawn(self):
        self._ensure_queue()
        self.current = {
            "x": 2, "y": 1, "rotation": 0,
            "colors": self.pair_queue.popleft()
        }
        self._ensure_queue()
        if not self._valid(self.current["x"], self.current["y"],
                           self.current["rotation"]):
            self.game_over = True

    def _cells(self, x, y, rotation):
        dx, dy = OFFSETS[rotation % 4]
        return ((x, y), (x + dx, y + dy))

    def _valid(self, x, y, rotation):
        for cx, cy in self._cells(x, y, rotation):
            if cx < 0 or cx >= WIDTH or cy < 0 or cy >= HEIGHT:
                return False
            if self.board[cy][cx] is not None:
                return False
        return True

    def _move(self, dx, dy):
        if self.current is None or self.game_over:
            return False
        p = self.current
        if self._valid(p["x"] + dx, p["y"] + dy, p["rotation"]):
            p["x"] += dx
            p["y"] += dy
            return True
        return False

    def _rotate(self, direction):
        if self.current is None or self.game_over:
            return False
        p = self.current
        new_rot = (p["rotation"] + direction) % 4
        # Small wall/floor kicks make rotation near edges less frustrating.
        for kx, ky in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            if self._valid(p["x"] + kx, p["y"] + ky, new_rot):
                p["x"] += kx
                p["y"] += ky
                p["rotation"] = new_rot
                return True
        return False

    def _land(self):
        p = self.current

        if p is None:
            return

        cells = self._cells(
            p["x"],
            p["y"],
            p["rotation"]
        )

        for (x, y), color in zip(cells, p["colors"]):
            if 0 <= y < HEIGHT:
                self.board[y][x] = color

        self.current = None

        # Always apply gravity immediately.
        self._apply_gravity()

        if self.animate:
            self.chain = 0
            self._start_animated_resolution()
        else:
            gained, chains = self._resolve()
            self.score += gained
            self.chain = chains
            self.spawn()

    def _apply_gravity(self):
        """Make every column fall independently toward the bottom."""
        moved = False

        for x in range(WIDTH):
            # Collect all occupied cells, preserving their order.
            puyos = [
                self.board[y][x]
                for y in range(HEIGHT)
                if self.board[y][x] is not None
            ]

            # Place them at the bottom of the column.
            new_column = (
                [None] * (HEIGHT - len(puyos)) + puyos
            )

            for y in range(HEIGHT):
                if self.board[y][x] != new_column[y]:
                    moved = True

                self.board[y][x] = new_column[y]

        return moved

    def _components(self):
        seen = set()
        groups = []
        for y in range(HEIGHT):
            for x in range(WIDTH):
                color = self.board[y][x]
                if color is None or color == GARBAGE or (x, y) in seen:
                    continue
                stack = [(x, y)]
                seen.add((x, y))
                group = []
                while stack:
                    cx, cy = stack.pop()
                    group.append((cx, cy))
                    for nx, ny in ((cx+1, cy), (cx-1, cy),
                                   (cx, cy+1), (cx, cy-1)):
                        if (0 <= nx < WIDTH and 0 <= ny < HEIGHT
                                and (nx, ny) not in seen
                                and self.board[ny][nx] == color):
                            seen.add((nx, ny))
                            stack.append((nx, ny))
                groups.append(group)
        return groups

    def _resolve(self):
        total_score = 0
        chain_count = 0

        while True:
            groups = [
                group
                for group in self._components()
                if len(group) >= 4
            ]

            if not groups:
                break

            chain_count += 1

            popped = sum(len(group) for group in groups)
            popped_cells = {cell for group in groups for cell in group}

            # Remove matching groups.
            for x, y in popped_cells:
                self.board[y][x] = None

            # Adjacent nuisance puyos disappear with a color clear, but do
            # not contribute to the clear score or chain size.
            adjacent_garbage = {
                (nx, ny)
                for x, y in popped_cells
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
                if 0 <= nx < WIDTH and 0 <= ny < HEIGHT
                and self.board[ny][nx] == GARBAGE
            }
            for x, y in adjacent_garbage:
                self.board[y][x] = None

            # Award points.
            chain_bonus = 2 ** min(chain_count - 1, 8)
            total_score += popped * 10 * chain_bonus

            # Let unsupported Puyos fall independently.
            self._apply_gravity()

        return total_score, chain_count

    def add_garbage(self, count):
        """Drop up to five rows of garbage across distinct randomly chosen columns."""
        if count < 0:
            raise ValueError("Garbage count cannot be negative")

        count = min(count, 5 * WIDTH)
        while count:
            row_width = min(count, WIDTH)
            columns = self.rng.sample(range(WIDTH), row_width)
            for x in columns:
                height = sum(
                    self.board[y][x] is not None for y in range(HEIGHT)
                )
                y = HEIGHT - height - 1
                if y < 0:
                    self.game_over = True
                    self.current = None
                    return True
                self.board[y][x] = GARBAGE

            count -= row_width

            if self.current and not self._valid(
                self.current["x"], self.current["y"], self.current["rotation"]
            ):
                self.game_over = True
                self.current = None
                break

        return self.game_over

    def step(self, action):
        """Apply one discrete action; return (reward, done, info)."""
        if self.resolving:
            return 0, False, {
                "score": self.score,
                "chain": self.chain,
                "resolving": True
            }
        if self.game_over:
            return 0, True, {"score": self.score, "chain": self.chain}
        reward = 0
        if action == "left":
            self._move(-1, 0)
        elif action == "right":
            self._move(1, 0)
        elif action == "down":
            if not self._move(0, 1):
                before = self.score
                self._land()
                reward = self.score - before
        elif action == "rotate_cw":
            self._rotate(1)
        elif action == "rotate_ccw":
            self._rotate(-1)
        elif action == "drop":
            while self._move(0, 1):
                pass
            before = self.score
            self._land()
            reward = self.score - before
        elif action == "wait":
            pass
        else:
            raise ValueError(f"Unknown action: {action}")
        return reward, self.game_over, {
            "score": self.score, "chain": self.chain,
            "game_over": self.game_over
        }

    def observe(self):
        """Return a fresh, serializable observation for an AI agent."""
        self._ensure_queue()
        return {
            "board": tuple(tuple(row) for row in self.board),
            "current": None if self.current is None else {
                "x": self.current["x"], "y": self.current["y"],
                "rotation": self.current["rotation"],
                "colors": tuple(self.current["colors"]),
            },
            "next": tuple(tuple(pair) for pair in list(self.pair_queue)[:2]),
            "score": self.score,
            "chain": self.chain,
            "garbage": sum(cell == GARBAGE for row in self.board for cell in row),
            "game_over": self.game_over,
            "width": WIDTH,
            "height": HEIGHT,
        }

    def legal_actions(self):
        """Actions that can be applied now (drop/wait always included)."""
        if self.game_over or self.current is None:
            return []
        p = self.current
        legal = ["drop", "wait"]
        if self._valid(p["x"] - 1, p["y"], p["rotation"]):
            legal.append("left")
        if self._valid(p["x"] + 1, p["y"], p["rotation"]):
            legal.append("right")
        if self._valid(p["x"], p["y"] + 1, p["rotation"]):
            legal.append("down")
        if any(self._valid(p["x"] + kx, p["y"] + ky,
                           (p["rotation"] + d) % 4)
               for d in (-1, 1) for kx, ky in
               ((0, 0), (-1, 0), (1, 0), (0, -1))):
            legal.extend(("rotate_cw", "rotate_ccw"))
        return legal

    def _start_animated_resolution(self):
        """Begin resolving groups without blocking the game loop."""
        self.resolving = True
        self.clearing_group = []
        self.clear_timer = 0
        self._find_next_group()


    def _find_next_group(self):
        """Find the next group that should disappear."""
        groups = [
            group for group in self._components()
            if len(group) >= 4
        ]

        if groups:
            # Highlight one group at a time.
            self.clearing_group = groups[0]
            self.clear_timer = self.clear_delay
        else:
            # No more matches: finish resolving and spawn.
            self.resolving = False
            self.clearing_group = []
            self.spawn()


    def update(self, dt):
        """Advance animated resolution using elapsed milliseconds."""
        if not self.resolving:
            return

        self.clear_timer -= dt

        if self.clear_timer <= 0:
            # Remove the highlighted group.
            for x, y in self.clearing_group:
                self.board[y][x] = None

            # Award points.
            popped = len(self.clearing_group)
            popped_cells = set(self.clearing_group)
            self.chain += 1

            chain_bonus = 2 ** min(self.chain - 1, 8)
            self.score += popped * 10 * chain_bonus

            adjacent_garbage = {
                (nx, ny)
                for x, y in popped_cells
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
                if 0 <= nx < WIDTH and 0 <= ny < HEIGHT
                and self.board[ny][nx] == GARBAGE
            }
            for x, y in popped_cells | adjacent_garbage:
                self.board[y][x] = None

            # Apply gravity independently to every column.
            self._apply_gravity()

            # Find the next group, if one exists.
            self._find_next_group()


class PuyoVersusMatch:
    """Two-player placement-based versus match with score-cancelled garbage."""

    SCORE_PER_GARBAGE = 70

    def __init__(self, seed=None, animate=False):
        rng = random.Random(seed)
        seeds = [rng.randrange(2**32), rng.randrange(2**32)]
        self.players = [
            PuyoEnv(seed=seeds[0], animate=animate),
            PuyoEnv(seed=seeds[1], animate=animate),
        ]
        self.score_remainders = [0, 0]
        self.turn = 0
        self.winner = None

    def reset(self, seed=None):
        rng = random.Random(seed)
        for player, player_seed in zip(
            self.players, (rng.randrange(2**32), rng.randrange(2**32))
        ):
            player.reset(seed=player_seed)
        self.score_remainders = [0, 0]
        self.turn = 0
        self.winner = None
        return self.observe()

    def observe(self):
        return {
            "players": tuple(player.observe() for player in self.players),
            "winner": self.winner,
            "turn": self.turn,
        }

    def step(self, actions):
        """Apply one action per player and return (obs, rewards, done, info).

        Every 70 newly scored points sends one garbage puyo. The remaining
        score (0-69 points) carries over to the player's next clear. Simultaneous
        attacks cancel each other before any remaining garbage is dropped.
        """
        if len(actions) != 2:
            raise ValueError("actions must contain one action for each player")
        if self.winner is not None:
            return self.observe(), (0, 0), True, {"winner": self.winner}

        score_gained = []
        for player, action in zip(self.players, actions):
            previous_score = player.score
            player.step(action)
            score_gained.append(player.score - previous_score)

        attacks = []
        for i, gained in enumerate(score_gained):
            total = self.score_remainders[i] + gained
            attack, self.score_remainders[i] = divmod(total, self.SCORE_PER_GARBAGE)
            attacks.append(attack)

        cancelled_count = min(attacks)
        cancelled = (cancelled_count, cancelled_count)
        attacks = [attack - cancelled_count for attack in attacks]
        for target in range(2):
            incoming = attacks[1 - target]
            if incoming:
                self.players[target].add_garbage(incoming)

        self.turn += 1
        done = any(player.game_over for player in self.players)
        if done:
            if self.players[0].game_over and self.players[1].game_over:
                self.winner = -1
            else:
                self.winner = 1 if self.players[0].game_over else 0

        rewards = [score_gained[0] / 10.0, score_gained[1] / 10.0]
        if done:
            if self.winner == -1:
                rewards = [0.0, 0.0]
            else:
                rewards[self.winner] += 100.0
                rewards[1 - self.winner] -= 100.0

        return self.observe(), tuple(rewards), done, {
            "score_gained": tuple(score_gained),
            "score_remainders": tuple(self.score_remainders),
            "garbage_sent": (attacks[0], attacks[1]),
            "garbage_cancelled": cancelled,
            "winner": self.winner,
        }


def choose_random_action(env):
    """Tiny example agent; replace with your own policy."""
    return random.choice(env.legal_actions())


def choose_greedy_drop(env):
    """Example placement agent: test reachable pair placements and score them.

    This evaluates the immediate result only. It is a useful baseline, not a
    strong Puyo strategy. It uses the same public observation as other agents.
    """
    best_action = "drop"
    best_value = float("-inf")
    # Search horizontal positions and four orientations by simulating controls.
    # BFS over movement/rotation states, then evaluate each reachable drop.
    start = env.current
    if start is None:
        return "wait"
    queue = deque([(start["x"], start["y"], start["rotation"], [])])
    visited = {(start["x"], start["y"], start["rotation"])}
    candidates = []
    while queue:
        x, y, rot, path = queue.popleft()
        # A placement is available if it cannot fall further.
        if not env._valid(x, y + 1, rot):
            candidates.append((x, y, rot, path + ["drop"]))
        for action, nx, ny, nr in (
            ("left", x-1, y, rot), ("right", x+1, y, rot),
            ("down", x, y+1, rot),
            ("rotate_cw", x, y, (rot+1) % 4),
            ("rotate_ccw", x, y, (rot-1) % 4),
        ):
            state = (nx, ny, nr)
            if state not in visited and env._valid(nx, ny, nr):
                visited.add(state)
                queue.append((nx, ny, nr, path + [action]))

    original_board = [row[:] for row in env.board]
    original_score = env.score
    original_chain = env.chain
    original_current = dict(env.current)
    for x, y, rot, path in candidates:
        sim = PuyoEnv(seed=0)
        sim.board = [row[:] for row in original_board]
        sim.current = {"x": x, "y": y, "rotation": rot,
                       "colors": original_current["colors"]}
        sim.pair_queue = deque(env.pair_queue)
        sim.score = original_score
        sim.game_over = False
        sim._land()
        heights = [sum(1 for row in sim.board if row[c] is not None)
                   for c in range(WIDTH)]
        # Prefer clears, then low/flat boards; penalize near-top columns.
        value = (sim.score - original_score) * 10
        value -= sum(h * h for h in heights) * 0.7
        value -= max(heights) * 3
        if sim.game_over:
            value -= 10000
        if value > best_value:
            best_value, best_action = value, (path[0] if path else "drop")
    return best_action


def run_versus_pygame(two_player=False):
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit("Install pygame first: pip install pygame") from exc

    pygame.init()
    pygame.key.set_repeat(180, 90)
    pygame.display.set_caption("Puyo Puyo - Local Versus")

    cell = 34
    margin = 20
    board_width = WIDTH * cell
    board_height = HEIGHT * cell
    gap = 70
    panel_width = 2 * board_width + gap + 2 * margin
    screen = pygame.display.set_mode(
        (panel_width, board_height + 200 + 2 * margin)
    )
    clock = pygame.time.Clock()
    title_font = pygame.font.SysFont("consolas", 24, bold=True)
    font = pygame.font.SysFont("consolas", 18)
    small = pygame.font.SysFont("consolas", 14)
    colors = {
        "R": (230, 75, 75), "G": (70, 190, 100),
        "B": (75, 130, 235), "Y": (245, 210, 65),
        GARBAGE: (155, 155, 165),
    }

    match = PuyoVersusMatch(animate=False)
    gravity_timer = 0
    gravity_interval = 500
    ai_timer = 0
    ai_interval = 120
    running = True

    def apply_actions(actions):
        nonlocal match
        match.step(actions)

    def draw_player(index):
        env = match.players[index]
        left = margin + index * (board_width + gap)
        top = margin + 75
        label = f"PLAYER {index + 1}"
        if index == 1 and not two_player:
            label += " (CPU)"
        screen.blit(title_font.render(label, True, (245, 245, 250)), (left, margin))
        screen.blit(font.render(f"Score: {env.score}", True, (225, 230, 240)),
                    (left, margin + 36))
        garbage_count = sum(
            cell == GARBAGE for row in env.board for cell in row
        )
        screen.blit(font.render(f"Trash: {garbage_count}", True, (225, 230, 240)),
                    (left + 120, margin + 36))

        pygame.draw.rect(screen, (38, 43, 56),
                         (left, top, board_width, board_height), border_radius=8)
        for y in range(HEIGHT):
            for x in range(WIDTH):
                rect = (
                    left + x * cell + 1,
                    top + y * cell + 1,
                    cell - 2,
                    cell - 2,
                )
                pygame.draw.rect(screen, (48, 54, 68), rect, border_radius=4)
                color = env.board[y][x]
                if color:
                    center = (left + x * cell + cell // 2,
                              top + y * cell + cell // 2)
                    pygame.draw.circle(screen, colors[color], center, cell // 2 - 3)
                    pygame.draw.circle(screen, (255, 255, 255),
                                       (center[0] - 4, center[1] - 5), 3)

        if env.current and not env.game_over:
            for (x, y), color in zip(
                env._cells(
                    env.current["x"], env.current["y"], env.current["rotation"]
                ),
                env.current["colors"],
            ):
                center = (left + x * cell + cell // 2,
                          top + y * cell + cell // 2)
                pygame.draw.circle(screen, colors[color], center, cell // 2 - 3)
                pygame.draw.circle(screen, (255, 255, 255),
                                   (center[0] - 4, center[1] - 5), 3)

        next_text = "Next:"
        screen.blit(small.render(next_text, True, (190, 200, 215)),
                    (left, top + board_height + 10))
        for pair_index, pair in enumerate(list(env.pair_queue)[:2]):
            pair_x = left + 55 + pair_index * 100
            for color_index, color in enumerate(pair):
                center = (pair_x + color_index * 26, top + board_height + 25)
                pygame.draw.circle(screen, colors[color], center, 11)

    controls = ["P1: A/D move, W soft drop, Q/E rotate, Space hard drop"]
    if two_player:
        controls.append(
            "P2: Left/Right move, Down soft drop, ,/. rotate, Enter hard drop"
        )
    else:
        controls.append("P2: CPU uses a simple greedy placement strategy")
    controls.append("R: restart    Esc: quit")

    while running:
        dt = clock.tick(60)
        gravity_timer += dt
        ai_timer += dt
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    match.reset()
                    gravity_timer = 0
                    ai_timer = 0
                elif match.winner is None:
                    player_actions = {
                        pygame.K_a: (0, "left"),
                        pygame.K_d: (0, "right"),
                        pygame.K_w: (0, "down"),
                        pygame.K_q: (0, "rotate_ccw"),
                        pygame.K_e: (0, "rotate_cw"),
                        pygame.K_SPACE: (0, "drop"),
                    }
                    if two_player:
                        player_actions.update({
                            pygame.K_LEFT: (1, "left"),
                            pygame.K_RIGHT: (1, "right"),
                            pygame.K_DOWN: (1, "down"),
                            pygame.K_COMMA: (1, "rotate_ccw"),
                            pygame.K_PERIOD: (1, "rotate_cw"),
                            pygame.K_RETURN: (1, "drop"),
                        })
                    mapped = player_actions.get(event.key)
                    if mapped:
                        actions = ["wait", "wait"]
                        actions[mapped[0]] = mapped[1]
                        apply_actions(actions)

        if (
            not two_player
            and match.winner is None
            and ai_timer >= ai_interval
            and match.players[1].current is not None
        ):
            ai_timer = 0
            apply_actions(("wait", choose_greedy_drop(match.players[1])))

        if gravity_timer >= gravity_interval and match.winner is None:
            gravity_timer %= gravity_interval
            apply_actions(("down", "down"))

        screen.fill((22, 25, 34))
        draw_player(0)
        draw_player(1)
        info_y = margin + 75 + board_height + 55
        for i, line in enumerate(controls):
            screen.blit(small.render(line, True, (190, 200, 215)),
                        (margin, info_y + i * 20))

        if match.winner is not None:
            if match.winner == -1:
                message = "DRAW - press R to restart"
            else:
                message = f"PLAYER {match.winner + 1} WINS - press R to restart"
            banner = title_font.render(message, True, (255, 235, 150))
            screen.blit(
                banner,
                (panel_width // 2 - banner.get_width() // 2, info_y + 60),
            )

        pygame.display.flip()

    pygame.quit()


def run_pygame():
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit("Install pygame first: pip install pygame") from exc

    pygame.init()
    pygame.display.set_caption("Puyo Puyo — Human / AI")
    cell = 38
    margin = 22
    board_w, board_h = WIDTH * cell, HEIGHT * cell
    screen = pygame.display.set_mode((board_w + 250, board_h + margin * 2))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 22)
    small = pygame.font.SysFont("consolas", 16)
    env = PuyoEnv(animate=True)
    ai_mode = False
    fall_timer = 0
    fall_interval = 550
    ai_timer = 0
    ai_interval = 120
    colors = {
        "R": (230, 75, 75), "G": (70, 190, 100),
        "B": (75, 130, 235), "Y": (245, 210, 65),
        GARBAGE: (150, 150, 160),
    }
    bg = (22, 25, 34)
    board_bg = (38, 43, 56)

    def draw_puyo(cx, cy, color, radius=16):
        px = margin + cx * cell + cell // 2
        py = margin + cy * cell + cell // 2
        pygame.draw.circle(screen, colors[color], (px, py), radius)
        pygame.draw.circle(screen, (255, 255, 255), (px-5, py-6), 4)

    running = True
    while running:
        dt = clock.tick(60)
        env.update(dt)
        fall_timer += dt
        ai_timer += dt
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    env.reset()
                elif event.key == pygame.K_TAB:
                    ai_mode = not ai_mode
                elif not ai_mode and not env.game_over:
                    key_actions = {
                        pygame.K_LEFT: "left", pygame.K_RIGHT: "right",
                        pygame.K_DOWN: "down", pygame.K_UP: "rotate_cw",
                        pygame.K_x: "rotate_cw", pygame.K_z: "rotate_ccw",
                        pygame.K_SPACE: "drop",
                    }
                    if event.key in key_actions:
                        env.step(key_actions[event.key])

        if not env.game_over:
            if ai_mode and ai_timer >= ai_interval:
                ai_timer = 0
                # Swap this function for your own agent.
                env.step(choose_greedy_drop(env))
            elif not ai_mode and fall_timer >= fall_interval:
                fall_timer = 0
                env.step("down")
        else:
            fall_timer = 0

        screen.fill(bg)
        pygame.draw.rect(screen, board_bg,
                         (margin, margin, board_w, board_h), border_radius=8)
        for y in range(HEIGHT):
            for x in range(WIDTH):
                rect = (margin + x*cell + 1, margin + y*cell + 1,
                        cell-2, cell-2)
                pygame.draw.rect(screen, (48, 54, 68), rect, border_radius=4)
                value = env.board[y][x]
                if value:
                    draw_puyo(x, y, value)

                    if (x, y) in env.clearing_group:
                        px = margin + x * cell + cell // 2
                        py = margin + y * cell + cell // 2

                        # Pulsating white outline.
                        pulse = 19 + int(3 * abs(
                            pygame.math.Vector2(
                                pygame.time.get_ticks() % 700, 0
                            ).x / 700 - 0.5
                        ))

                        pygame.draw.circle(
                            screen,
                            (255, 255, 255),
                            (px, py),
                            pulse,
                            3
                        )

        if env.current and not env.game_over:
            for (x, y), color in zip(
                    env._cells(env.current["x"], env.current["y"],
                               env.current["rotation"]),
                    env.current["colors"]):
                draw_puyo(x, y, color)

        panel_x = margin + board_w + 24
        screen.blit(font.render("PUYO PUYO", True, (245, 245, 250)),
                    (panel_x, 30))
        screen.blit(font.render(f"Score: {env.score}", True, (245, 245, 250)),
                    (panel_x, 80))
        screen.blit(font.render("Next", True, (245, 245, 250)),
                    (panel_x, 140))
        for i, pair in enumerate(list(env.pair_queue)[:2]):
            draw_x = panel_x - margin
            for j, color in enumerate(pair):
                px = draw_x + 32 + j*38
                py = 205 + i*75
                pygame.draw.circle(screen, colors[color], (px, py), 16)
                pygame.draw.circle(screen, (255,255,255), (px-5,py-6), 4)
        mode = "AI" if ai_mode else "Human"
        screen.blit(small.render(f"Mode: {mode} (TAB)", True,
                                 (190, 200, 215)), (panel_x, 330))
        controls = ["Arrows: move/drop", "Up/X: rotate CW",
                    "Z: rotate CCW", "Space: hard drop",
                    "R: restart", "Esc: quit"]
        for i, line in enumerate(controls):
            screen.blit(small.render(line, True, (190, 200, 215)),
                        (panel_x, 375 + i*25))
        if env.game_over:
            overlay = pygame.Surface((board_w, board_h), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 175))
            screen.blit(overlay, (margin, margin))
            msg = font.render("GAME OVER", True, (255, 230, 230))
            screen.blit(msg, (margin + 55, margin + board_h//2 - 15))
            sub = small.render("Press R to restart", True, (255,255,255))
            screen.blit(sub, (margin + 78, margin + board_h//2 + 20))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true",
                        help="Run a short headless random-agent demo.")
    parser.add_argument("--versus", action="store_true",
                        help="Play against the CPU in a versus match.")
    parser.add_argument("--two-player", action="store_true",
                        help="Use manual controls for both versus players.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.versus:
        run_versus_pygame(two_player=args.two_player)
    elif args.headless:
        env = PuyoEnv(seed=args.seed)
        while not env.game_over:
            env.step(choose_random_action(env))
        print(f"Game over. Score: {env.score}")
    else:
        run_pygame()
