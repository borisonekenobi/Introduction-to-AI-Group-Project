"""Compare the PPO and afterstate agents side-by-side (GUI or headless benchmark)."""
import argparse
import json
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pygame
import torch as th
from stable_baselines3 import PPO

from game.puyopuyo import HEIGHT, PuyoEnv, WIDTH
from training.afterstate.train_afterstate import AfterstateValueNet, choose_afterstate_move, PLACEMENTS
from training.ppo.train_ppo import COLOR_MAP

GAMMA = 0.985


def encode_ppo_obs(env):
    """Build the dict observation expected by PuyoGymWrapper / PPO."""
    obs = env.observe()
    board = np.zeros((5, HEIGHT, WIDTH), dtype=np.float32)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            board[COLOR_MAP[obs["board"][y][x]], y, x] = 1.0

    pieces = np.zeros(24, dtype=np.float32)
    all_pairs = []
    if obs["current"]:
        all_pairs.append(obs["current"]["colors"])
    all_pairs.extend(obs["next"][:2])

    for i, pair in enumerate(all_pairs[:3]):
        for j, color in enumerate(pair):
            idx = i * 8 + j * 4 + (COLOR_MAP[color] - 1)
            pieces[idx] = 1.0

    return {"board": board, "pieces": pieces}


def load_afterstate_policy(weights_path, device):
    network = AfterstateValueNet().to(device)
    state_dict = th.load(weights_path, map_location=device, weights_only=True)
    network.load_state_dict(state_dict)
    network.eval()

    def choose_action_idx(env):
        candidate, _, _, _ = choose_afterstate_move(
            network, env, device, gamma=GAMMA
        )
        return candidate[0]

    return choose_action_idx


def load_ppo_policy(model_path, device):
    model = PPO.load(model_path, device=str(device))

    def choose_action_idx(env):
        obs = encode_ppo_obs(env)
        action, _ = model.predict(obs, deterministic=True)
        return int(np.asarray(action).item())

    return choose_action_idx


class AnimatedAgentRunner:
    """Manages independent movement, chain flashing, and gravity animations for one agent."""

    def __init__(self, name, choose_action_fn, seed):
        self.name = name
        self.choose_action_fn = choose_action_fn
        self.env = PuyoEnv(seed=seed, animate=False)
        self.phase = "THINK"
        self.move_queue = []
        self.flashing_cells = set()
        self.flash_ticks = 0
        self.pending_chain = 0
        self.longest_chain = 0
        self.moves = 0

    def reset(self, seed):
        self.env.reset(seed=seed)
        self.phase = "THINK"
        self.move_queue.clear()
        self.flashing_cells.clear()
        self.flash_ticks = 0
        self.pending_chain = 0
        self.longest_chain = 0
        self.moves = 0

    def _build_steps(self, action_idx):
        target_x, target_rot = PLACEMENTS[action_idx]
        steps = []
        if self.env.current is None:
            return steps

        curr_rot = self.env.current["rotation"]
        rot_diff = (target_rot - curr_rot) % 4
        if rot_diff == 3:
            steps.append("rotate_ccw")
        else:
            for _ in range(rot_diff):
                steps.append("rotate_cw")

        curr_x = self.env.current["x"]
        dx = 1 if target_x > curr_x else -1
        for _ in range(abs(target_x - curr_x)):
            steps.append("right" if dx > 0 else "left")

        for _ in range(HEIGHT):
            steps.append("fall")
        return steps

    def _lock_piece(self):
        p = self.env.current
        if p is None:
            return
        cells = self.env._cells(p["x"], p["y"], p["rotation"])
        for (x, y), color in zip(cells, p["colors"]):
            if 0 <= y < HEIGHT:
                self.env.board[y][x] = color
        self.env.current = None
        self.env._apply_gravity()
        self.pending_chain = 0
        self.moves += 1

    def _check_matches(self, anim_fps):
        groups = [g for g in self.env._components() if len(g) >= 4]
        if groups:
            self.flashing_cells = {cell for grp in groups for cell in grp}
            self.flash_ticks = max(3, anim_fps // 4)
            self.phase = "FLASH"
        else:
            self.env.spawn()
            self.phase = "THINK"

    def step_animation(self, anim_fps):
        """Advance one animation tick independently of the other agent. Returns True if just died."""
        if self.env.game_over:
            return False

        if self.phase == "THINK":
            if self.env.current is None:
                self.env.spawn()
                if self.env.game_over:
                    return True
            action_idx = self.choose_action_fn(self.env)
            self.move_queue = self._build_steps(action_idx)
            self.phase = "MOVE"

        elif self.phase == "MOVE":
            if not self.move_queue:
                self._lock_piece()
                self._check_matches(anim_fps)
                return self.env.game_over

            cmd = self.move_queue.pop(0)
            if cmd == "rotate_cw":
                self.env._rotate(1)
            elif cmd == "rotate_ccw":
                self.env._rotate(-1)
            elif cmd == "left":
                self.env._move(-1, 0)
            elif cmd == "right":
                self.env._move(1, 0)
            elif cmd == "fall":
                moved1 = self.env._move(0, 1)
                moved2 = self.env._move(0, 1) if moved1 else False
                if not moved1 or not moved2:
                    self.move_queue.clear()
                    self._lock_piece()
                    self._check_matches(anim_fps)

        elif self.phase == "FLASH":
            self.flash_ticks -= 1
            if self.flash_ticks <= 0:
                popped = len(self.flashing_cells)
                for x, y in self.flashing_cells:
                    self.env.board[y][x] = None
                self.pending_chain += 1
                self.env.chain = self.pending_chain
                self.longest_chain = max(self.longest_chain, self.pending_chain)
                chain_bonus = 2 ** min(self.pending_chain - 1, 8)
                self.env.score += popped * 10 * chain_bonus
                self.flashing_cells.clear()
                self.phase = "GRAVITY"

        elif self.phase == "GRAVITY":
            self.env._apply_gravity()
            self._check_matches(anim_fps)

        return self.env.game_over


class SideBySideVisualizer:
    """Renders both agents side-by-side on identical seeds with game-over continuation prompts."""

    def __init__(self, ppo_fn, afterstate_fn, initial_seed=None):
        self.rng = random.Random(initial_seed) if initial_seed is not None else random.SystemRandom()
        self.current_seed = self.rng.randrange(2 ** 32)

        self.left = AnimatedAgentRunner("PPO Agent", ppo_fn, self.current_seed)
        self.right = AnimatedAgentRunner("Afterstate GPU Agent", afterstate_fn, self.current_seed)

        pygame.init()
        self.width, self.height = 980, 680
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Puyo Puyo AI Comparison - PPO vs Afterstate GPU")
        self.font = pygame.font.SysFont("consolas", 15)
        self.title_font = pygame.font.SysFont("consolas", 20, bold=True)
        self.banner_font = pygame.font.SysFont("consolas", 17, bold=True)

        self.anim_fps = 18
        self.paused = False
        self.prompt_active = False
        self.first_loser_name = ""
        self.allow_solo_continue = False

    def _restart_new_seed(self):
        self.current_seed = self.rng.randrange(2 ** 32)
        self.left.reset(self.current_seed)
        self.right.reset(self.current_seed)
        self.prompt_active = False
        self.first_loser_name = ""
        self.allow_solo_continue = False

    def _draw_puyo(self, cx, cy, radius, color_code, flashing=False):
        colors = {
            "R": (235, 75, 75),
            "G": (75, 215, 110),
            "B": (75, 145, 245),
            "Y": (245, 210, 65),
        }
        if color_code in colors:
            pygame.draw.circle(self.screen, colors[color_code], (cx, cy), radius)
            pygame.draw.circle(
                self.screen, (255, 255, 255), (cx - 3, cy - 3), max(2, radius // 4)
            )
            if flashing:
                pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), radius + 2, 3)

    def _draw_agent_panel(self, runner, ox, oy, accent_color):
        cell = 28
        env = runner.env

        # Agent Header
        title = self.title_font.render(runner.name, True, accent_color)
        self.screen.blit(title, (ox, oy - 36))

        # Board Frame
        board_w, board_h = WIDTH * cell, HEIGHT * cell
        pygame.draw.rect(
            self.screen, (75, 82, 102), (ox - 4, oy - 4, board_w + 8, board_h + 8), 2
        )

        # Grid & Settled Puyos
        for y in range(HEIGHT):
            for x in range(WIDTH):
                rect = (ox + x * cell + 1, oy + y * cell + 1, cell - 2, cell - 2)
                pygame.draw.rect(self.screen, (28, 31, 40), rect, border_radius=5)
                piece = env.board[y][x]
                if piece is not None:
                    self._draw_puyo(
                        ox + x * cell + cell // 2,
                        oy + y * cell + cell // 2,
                        cell // 2 - 2,
                        piece,
                        flashing=(x, y) in runner.flashing_cells,
                    )

        # Falling Active Pair
        if env.current is not None and not env.game_over:
            p = env.current
            for (cx, cy), color in zip(env._cells(p["x"], p["y"], p["rotation"]), p["colors"]):
                if 0 <= cx < WIDTH and 0 <= cy < HEIGHT:
                    self._draw_puyo(
                        ox + cx * cell + cell // 2,
                        oy + cy * cell + cell // 2,
                        cell // 2 - 2,
                        color,
                    )

        # NEXT Queue Panel
        qx = ox + board_w + 18
        self.screen.blit(self.font.render("NEXT", True, (180, 185, 200)), (qx, oy))
        for idx, (p0, p1) in enumerate(list(env.pair_queue)[:2]):
            by = oy + 32 + idx * 72
            self._draw_puyo(qx + 20, by, 10, p1)
            self._draw_puyo(qx + 20, by + 24, 10, p0)

        # Chain Pop Banner
        if env.chain > 0 and not env.game_over:
            ctext = self.banner_font.render(f"{env.chain} CHAIN!", True, (255, 230, 90))
            self.screen.blit(ctext, (qx, oy + 185))

        # Game Over Overlay on Losing Board
        if env.game_over:
            overlay = pygame.Surface((board_w, board_h), pygame.SRCALPHA)
            overlay.fill((15, 15, 20, 175))
            self.screen.blit(overlay, (ox, oy))
            go_txt = self.title_font.render("GAME OVER", True, (255, 95, 95))
            self.screen.blit(go_txt, (ox + board_w // 2 - go_txt.get_width() // 2, oy + board_h // 2 - 12))

        # Stats Below Board
        stats = [
            f"Score:      {env.score:,}",
            f"Max Chain:  {runner.longest_chain}",
            f"Moves:      {runner.moves}",
            f"State:      {'LOST' if env.game_over else runner.phase}",
        ]
        for i, line in enumerate(stats):
            col = (255, 110, 110) if (i == 3 and env.game_over) else (215, 225, 235)
            self.screen.blit(self.font.render(line, True, col), (ox, oy + board_h + 16 + i * 22))

    def _draw_frame(self):
        self.screen.fill((18, 20, 26))

        # Top Bar: Seed & Controls
        top_info = self.font.render(
            f"Shared Seed: {self.current_seed}   |   Speed: {self.anim_fps} FPS   |   "
            f"[SPACE] Pause  [UP/DN] Speed  [R] New Seed",
            True,
            (170, 180, 195),
        )
        self.screen.blit(top_info, (35, 18))

        self._draw_agent_panel(self.left, ox=55, oy=90, accent_color=(115, 185, 255))
        self._draw_agent_panel(self.right, ox=535, oy=90, accent_color=(100, 245, 155))

        # Decision Prompt Modal when one agent loses (or when both have finished)
        if self.prompt_active:
            box_w, box_h = 760, 88
            bx = (self.width - box_w) // 2
            by = self.height - box_h - 18
            pygame.draw.rect(self.screen, (32, 36, 48), (bx, by, box_w, box_h), border_radius=10)
            pygame.draw.rect(self.screen, (255, 210, 90), (bx, by, box_w, box_h), 2, border_radius=10)

            both_dead = self.left.env.game_over and self.right.env.game_over
            if both_dead:
                msg1 = "Both agents have finished this seed!"
                msg2 = "Press [N] or [R] to start a new match with a new seed."
            else:
                msg1 = f"{self.first_loser_name} topped out first!"
                msg2 = "Press [C] to let the surviving agent continue  |  Press [N] for a new seed"

            t1 = self.banner_font.render(msg1, True, (255, 220, 110))
            t2 = self.font.render(msg2, True, (230, 235, 245))
            self.screen.blit(t1, (bx + (box_w - t1.get_width()) // 2, by + 16))
            self.screen.blit(t2, (bx + (box_w - t2.get_width()) // 2, by + 48))

        pygame.display.flip()

    def run(self):
        clock = pygame.time.Clock()
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_UP:
                        self.anim_fps = min(60, self.anim_fps + 3)
                    elif event.key == pygame.K_DOWN:
                        self.anim_fps = max(3, self.anim_fps - 3)
                    elif event.key == pygame.K_r or event.key == pygame.K_n:
                        self._restart_new_seed()
                    elif event.key == pygame.K_c and self.prompt_active:
                        if not (self.left.env.game_over and self.right.env.game_over):
                            self.prompt_active = False
                            self.allow_solo_continue = True
                    elif event.key == pygame.K_SPACE and not self.prompt_active:
                        self.paused = not self.paused

            if not self.paused and not self.prompt_active:
                left_died_now = self.left.step_animation(self.anim_fps)
                right_died_now = self.right.step_animation(self.anim_fps)

                if (left_died_now or right_died_now) and not self.allow_solo_continue:
                    self.prompt_active = True
                    if left_died_now and right_died_now:
                        self.first_loser_name = "Both agents"
                    elif left_died_now:
                        self.first_loser_name = self.left.name
                    else:
                        self.first_loser_name = self.right.name
                elif self.left.env.game_over and self.right.env.game_over:
                    self.prompt_active = True

            self._draw_frame()
            clock.tick(self.anim_fps if not (self.paused or self.prompt_active) else 30)

        pygame.quit()


def play_headless_game(choose_action_fn, seed, max_moves):
    env = PuyoEnv(seed=seed, animate=False)
    longest_chain = 0
    moves = 0
    while not env.game_over and moves < max_moves:
        action_idx = choose_action_fn(env)
        target_x, target_rot = PLACEMENTS[action_idx]
        while env.current and env.current["rotation"] != target_rot:
            if not env._rotate(1):
                break
        while env.current and env.current["x"] != target_x:
            dx = 1 if target_x > env.current["x"] else -1
            if not env._move(dx, 0):
                break
        _, _, info = env.step("drop")
        longest_chain = max(longest_chain, info["chain"])
        moves += 1
    return env.score, longest_chain, moves


def evaluate(name, choose_action_fn, seeds, max_moves):
    scores, chains, move_counts, per_seed_results = [], [], [], []
    started = time.perf_counter()
    for seed in seeds:
        score, longest_chain, moves = play_headless_game(choose_action_fn, seed, max_moves)
        scores.append(score)
        chains.append(longest_chain)
        move_counts.append(moves)
        per_seed_results.append({
            "seed": seed,
            "score": score,
            "longest_chain": longest_chain,
            "moves": moves,
        })
    elapsed = time.perf_counter() - started

    return {
        "agent": name,
        "mean_score": statistics.mean(scores),
        "median_score": statistics.median(scores),
        "max_score": max(scores),
        "min_score": min(scores),
        "best_chain": max(chains),
        "mean_moves": statistics.mean(move_counts),
        "seconds": elapsed,
        "games": per_seed_results,
    }


def print_results(results, games):
    print(f"\nComparison over {games} games per agent")
    headers = (
        f"{'Agent':<22}{'Mean':>10}{'Median':>10}{'Max':>10}{'Min':>8}"
        f"{'BestChain':>11}{'AvgMoves':>10}{'Time(s)':>9}"
    )
    print("-" * len(headers))
    print(headers)
    print("-" * len(headers))
    for result in results:
        print(
            f"{result['agent']:<22}"
            f"{result['mean_score']:>10.1f}"
            f"{result['median_score']:>10.1f}"
            f"{result['max_score']:>10}"
            f"{result['min_score']:>8}"
            f"{result['best_chain']:>11}"
            f"{result['mean_moves']:>10.1f}"
            f"{result['seconds']:>9.1f}"
        )
    print("-" * len(headers))


def main():
    parser = argparse.ArgumentParser(
        description="Visually or headlessly compare PPO and Afterstate agents on identical seeds."
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run the fast headless multi-game benchmark instead of the Pygame visual comparison.",
    )
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed the random test-set generator for a repeatable seed set.",
    )
    parser.add_argument("--max-moves", type=int, default=2000)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("../results/agent_comparison_results.json"),
        help="Where to save per-seed results and summary metrics in --no-gui mode.",
    )
    parser.add_argument(
        "--ppo",
        type=Path,
        default=Path(__file__).parent.parent / "models" / "puyo_ppo_agent.zip",
        help="Stable-Baselines3 PPO checkpoint.",
    )
    parser.add_argument(
        "--afterstate",
        type=Path,
        default=Path(__file__).parent.parent / "models" / "puyo_afterstate_best.pt",
        help="AfterstateValueNet state-dict checkpoint.",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.games <= 0 or args.max_moves <= 0:
        parser.error("--games and --max-moves must be positive")
    for checkpoint in (args.ppo, args.afterstate):
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")

    device = th.device(
        "cuda" if args.device == "auto" and th.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    print(f"Device: {device}")
    ppo_fn = load_ppo_policy(args.ppo, device)
    afterstate_fn = load_afterstate_policy(args.afterstate, device)

    if not args.no_gui:
        visualizer = SideBySideVisualizer(ppo_fn, afterstate_fn, initial_seed=args.seed)
        visualizer.run()
        return

    seed_rng = random.Random(args.seed) if args.seed is not None else random.SystemRandom()
    seeds = seed_rng.sample(range(2 ** 32), args.games)
    results = [
        evaluate("PPO", ppo_fn, seeds, args.max_moves),
        evaluate("Afterstate", afterstate_fn, seeds, args.max_moves),
    ]
    print_results(results, args.games)

    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "games_per_agent": args.games,
        "max_moves": args.max_moves,
        "seed_generator_seed": args.seed,
        "seeds": seeds,
        "checkpoints": {
            "ppo": str(args.ppo),
            "afterstate": str(args.afterstate),
        },
        "results": results,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.json.with_suffix(args.json.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(output, output_file, indent=2)
        output_file.write("\n")
    temporary_path.replace(args.json)
    print(f"Saved seed set and per-game results to {args.json}")


if __name__ == "__main__":
    main()
