"""Continue training a single-player PPO checkpoint in versus matches."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from puyo_env import PLACEMENTS, PuyoGymWrapper
from puyopuyo import PuyoEnv, PuyoVersusMatch


def snapshot_policy(model):
    """Create an independent, frozen copy of the learner's current policy."""
    policy = model.policy_class(
        model.observation_space,
        model.action_space,
        model.lr_schedule,
        **model.policy_kwargs,
    ).to(model.device)
    weights = {
        name: tensor.detach().clone()
        for name, tensor in model.policy.state_dict().items()
    }
    policy.load_state_dict(weights)
    policy.set_training_mode(False)
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy


def place_pair(env, action_idx):
    """Apply a placement action using the same controls as the single-player wrapper."""
    target_x, target_rot = PLACEMENTS[action_idx]
    while env.current and env.current["rotation"] != target_rot:
        if not env._rotate(1):
            break
    while env.current and env.current["x"] != target_x:
        dx = 1 if target_x > env.current["x"] else -1
        if not env._move(dx, 0):
            break


def choose_greedy_placement(env):
    """Choose the immediate placement with the best clear and board-height score."""
    best_action = 0
    best_value = float("-inf")

    for action_idx, (target_x, target_rot) in enumerate(PLACEMENTS):
        sim = PuyoEnv(seed=0)
        sim.board = [row[:] for row in env.board]
        sim.current = None if env.current is None else dict(env.current)
        sim.pair_queue = env.pair_queue.copy()
        sim.score = env.score
        sim.chain = env.chain
        sim.game_over = env.game_over

        while sim.current and sim.current["rotation"] != target_rot:
            if not sim._rotate(1):
                break
        while sim.current and sim.current["x"] != target_x:
            dx = 1 if target_x > sim.current["x"] else -1
            if not sim._move(dx, 0):
                break

        sim.step("drop")
        heights = [
            sum(row[x] is not None for row in sim.board)
            for x in range(len(sim.board[0]))
        ]
        value = (sim.score - env.score) * 10
        value -= sum(height * height for height in heights) * 0.7
        value -= max(heights) * 3
        if sim.game_over:
            value -= 10_000
        if value > best_value:
            best_action = action_idx
            best_value = value

    return best_action


class VersusPuyoGymEnv(gym.Env):
    """PPO-compatible single-agent view of Player 1 in a versus match."""

    metadata = {"render_modes": []}
    MAX_PLACEMENTS = 1000

    def __init__(self, opponent="greedy"):
        super().__init__()
        if opponent not in ("greedy", "random", "self-play"):
            raise ValueError(f"Unsupported opponent: {opponent}")
        self.opponent = opponent
        self.opponent_policy = None
        self.encoder = PuyoGymWrapper()
        self.observation_space = self.encoder.observation_space
        self.action_space = self.encoder.action_space
        self.match = None
        self.placements = 0
        self.episode_score = [0, 0]
        self.episode_garbage_sent = [0, 0]
        self.episode_garbage_received = [0, 0]

    def _observation(self):
        self.encoder.env = self.match.players[0]
        return self.encoder._encode_obs()

    def set_opponent_policy(self, policy):
        if self.opponent != "self-play":
            raise RuntimeError("Opponent policy snapshots require self-play mode.")
        self.opponent_policy = policy

    def _opponent_observation(self):
        self.encoder.env = self.match.players[1]
        observation = self.encoder._encode_obs()
        self.encoder.env = self.match.players[0]
        return observation

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.match = PuyoVersusMatch(seed=seed)
        self.placements = 0
        self.episode_score = [0, 0]
        self.episode_garbage_sent = [0, 0]
        self.episode_garbage_received = [0, 0]
        return self._observation(), {}

    def step(self, action):
        if self.match is None:
            raise RuntimeError("Call reset() before step().")
        action_idx = int(np.asarray(action).item())
        if not self.action_space.contains(action_idx):
            raise ValueError(f"Invalid placement action: {action_idx}")

        opponent_env = self.match.players[1]
        if self.opponent == "greedy":
            opponent_action = choose_greedy_placement(opponent_env)
        elif self.opponent == "random":
            opponent_action = int(self.np_random.integers(self.action_space.n))
        else:
            if self.opponent_policy is None:
                raise RuntimeError("Set an opponent policy before stepping self-play.")
            opponent_observation = self._opponent_observation()
            opponent_action, _ = self.opponent_policy.predict(
                opponent_observation, deterministic=False
            )
            opponent_action = int(np.asarray(opponent_action).item())

        place_pair(self.match.players[0], action_idx)
        place_pair(opponent_env, opponent_action)
        _, _, terminated, info = self.match.step(("drop", "drop"))
        self.placements += 1
        for player in range(2):
            self.episode_score[player] += info["score_gained"][player]
            self.episode_garbage_sent[player] += info["garbage_sent"][player]
            self.episode_garbage_received[player] += info["garbage_sent"][1 - player]

        sent = info["garbage_sent"][0]
        received = info["garbage_sent"][1]
        reward = info["score_gained"][0] / 10.0 + 5.0 * sent - received
        if terminated:
            reward += 100.0 if self.match.winner == 0 else -100.0

        truncated = self.placements >= self.MAX_PLACEMENTS and not terminated
        step_info = {
            **info,
            "win": self.match.winner == 0 if terminated else None,
            "placements": self.placements,
        }
        if terminated or truncated:
            if self.match.winner == -1:
                result = "draw"
            elif self.match.winner is None:
                result = "truncated"
            elif self.match.winner == 0:
                result = "win"
            else:
                result = "loss"
            step_info["episode_stats"] = {
                "result": result,
                "player_score": self.episode_score[0],
                "opponent_score": self.episode_score[1],
                "garbage_sent": self.episode_garbage_sent[0],
                "garbage_received": self.episode_garbage_received[0],
                "opponent_garbage_sent": self.episode_garbage_sent[1],
                "placements": self.placements,
            }
        return self._observation(), reward, terminated, truncated, step_info


class VersusTrainingCallback(BaseCallback):
    """Render live matches and persist episode-level training statistics."""

    def __init__(
        self,
        stats_path,
        opponent,
        self_play,
        self_play_interval,
        requested_timesteps,
        render_every=500,
        visualize=True,
    ):
        super().__init__()
        self.stats_path = Path(stats_path)
        self.render_every = render_every
        self.visualize = visualize
        self.episode_count = 0
        self.result_counts = {
            "win": 0, "loss": 0, "draw": 0, "truncated": 0,
        }
        self.episode_reward_total = 0.0
        self.player_score_total = 0
        self.opponent_score_total = 0
        self.latest_training_metrics = {}
        self.episode_return = 0.0
        self.episode_length = 0
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.config = {
            "opponent": opponent,
            "self_play": self_play,
            "self_play_interval": self_play_interval if self_play else None,
            "requested_timesteps": requested_timesteps,
        }
        self.pygame = None
        self.screen = None
        self.font = None
        self.small_font = None
        self.visualizer_open = False

    def _on_training_start(self):
        if not self.visualize or self.pygame is not None:
            return
        import pygame

        self.pygame = pygame
        pygame.init()
        pygame.display.set_caption("Puyo Versus Training")
        self.screen = pygame.display.set_mode((760, 500))
        self.font = pygame.font.SysFont("consolas", 20, bold=True)
        self.small_font = pygame.font.SysFont("consolas", 15)
        self.visualizer_open = True

    def _summary(self):
        completed = self.episode_count
        wins = self.result_counts["win"]
        losses = self.result_counts["loss"]
        draws = self.result_counts["draw"]
        rated_games = wins + losses + draws
        return {
            "timesteps": int(self.num_timesteps),
            "episodes": completed,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "truncated": self.result_counts["truncated"],
            "win_rate": wins / rated_games if rated_games else 0.0,
            "mean_episode_reward": (
                self.episode_reward_total / completed if completed else 0.0
            ),
            "mean_player_score": (
                self.player_score_total / completed
                if completed else 0.0
            ),
            "mean_opponent_score": (
                self.opponent_score_total / completed
                if completed else 0.0
            ),
        }

    def _write_stats(self):
        self.stats_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "started_at": self.started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "configuration": self.config,
            "summary": self._summary(),
            "latest_training_metrics": self.latest_training_metrics,
        }
        temporary_path = self.stats_path.with_suffix(
            self.stats_path.suffix + ".tmp"
        )
        with temporary_path.open("w", encoding="utf-8") as stats_file:
            json.dump(payload, stats_file, indent=2)
            stats_file.write("\n")
        temporary_path.replace(self.stats_path)

    def _record_episode(self, info, monitor_episode):
        episode_stats = info.get("episode_stats")
        if episode_stats is None:
            return
        self.episode_count += 1
        self.result_counts[episode_stats["result"]] += 1
        self.episode_reward_total += float(monitor_episode["r"])
        self.player_score_total += episode_stats["player_score"]
        self.opponent_score_total += episode_stats["opponent_score"]
        self.episode_return = 0.0
        self.episode_length = 0

    def _draw_board(self, env, x, label):
        pygame = self.pygame
        cell = 22
        y = 105
        colors = {
            None: (42, 46, 58),
            "R": (230, 75, 75),
            "G": (70, 190, 100),
            "B": (75, 130, 235),
            "Y": (245, 210, 65),
            "X": (155, 155, 165),
        }
        self.screen.blit(self.font.render(label, True, (240, 240, 250)), (x, 65))
        pygame.draw.rect(
            self.screen, (95, 105, 125),
            (x - 3, y - 3, 6 * cell + 6, 12 * cell + 6), 2
        )
        for row in range(12):
            for col in range(6):
                color = colors[env.board[row][col]]
                rect = (x + col * cell, y + row * cell, cell - 2, cell - 2)
                pygame.draw.rect(self.screen, color, rect, border_radius=4)
        if env.current and not env.game_over:
            for (col, row), color in zip(
                env._cells(
                    env.current["x"], env.current["y"], env.current["rotation"]
                ),
                env.current["colors"],
            ):
                pygame.draw.circle(
                    self.screen,
                    colors[color],
                    (x + col * cell + cell // 2, y + row * cell + cell // 2),
                    cell // 2 - 2,
                )
        garbage = sum(cell == "X" for row in env.board for cell in row)
        status = f"Score {env.score} | Chain {env.chain} | Trash {garbage}"
        self.screen.blit(
            self.small_font.render(status, True, (215, 220, 230)),
            (x, y + 12 * cell + 10),
        )

    def _render(self):
        if not self.visualizer_open:
            return
        pygame = self.pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.visualizer_open = False
                pygame.display.quit()
                return

        matches = self.training_env.get_attr("match")
        match = matches[0]
        if match is None:
            return
        self.screen.fill((18, 20, 27))
        title = self.font.render(
            f"Versus PPO | Steps {self.num_timesteps:,} | Episodes {self.episode_count}",
            True,
            (120, 200, 255),
        )
        self.screen.blit(title, (25, 20))
        self._draw_board(match.players[0], 95, "LEARNER")
        self._draw_board(match.players[1], 420, "OPPONENT")
        summary = self._summary()
        footer = (
            f"W/L/D {summary['wins']}/{summary['losses']}/{summary['draws']}  "
            f"Mean reward {summary['mean_episode_reward']:.1f}  "
            f"Win rate {summary['win_rate']:.1%}"
        )
        self.screen.blit(
            self.small_font.render(footer, True, (220, 225, 235)),
            (25, 440),
        )
        pygame.display.flip()

    def _on_step(self):
        rewards = self.locals.get("rewards", ())
        if len(rewards):
            self.episode_return += float(rewards[0])
            self.episode_length += 1

        infos = self.locals.get("infos", ())
        dones = self.locals.get("dones", ())
        for index, info in enumerate(infos):
            if index < len(dones) and dones[index]:
                self._record_episode(info, info.get("episode", {
                    "r": self.episode_return,
                    "l": self.episode_length,
                }))

        if self.visualizer_open and self.num_timesteps % self.render_every == 0:
            self._render()
        return True

    def _on_training_end(self):
        metric_names = (
            "train/loss",
            "train/policy_gradient_loss",
            "train/value_loss",
            "train/entropy_loss",
            "train/approx_kl",
            "train/clip_fraction",
        )
        values = self.model.logger.name_to_value
        metrics = {
            name: float(values[name])
            for name in metric_names
            if name in values and isinstance(values[name], (int, float, np.number))
        }
        self.latest_training_metrics = metrics

    def finalize(self):
        self._write_stats()
        self.close()

    def close(self):
        if self.visualizer_open and self.pygame is not None:
            self.pygame.quit()
            self.visualizer_open = False


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a PPO checkpoint against a Puyo versus opponent."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).with_name("puyo_ppo_agent.zip"),
        help="Existing Stable-Baselines3 PPO checkpoint.",
    )
    parser.add_argument("--opponent", choices=("greedy", "random"), default="greedy")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument(
        "--self-play",
        action="store_true",
        help="Train against frozen snapshots of the current policy.",
    )
    parser.add_argument(
        "--self-play-interval",
        type=int,
        default=50_000,
        help="Training steps between opponent snapshot updates.",
    )
    parser.add_argument("--output", type=Path, default=Path("puyo_ppo_versus"))
    parser.add_argument(
        "--stats",
        type=Path,
        help="JSON statistics path (defaults to <output>_stats.json).",
    )
    parser.add_argument("--render-every", type=int, default=500)
    parser.add_argument("--no-visualizer", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    if args.self_play_interval <= 0:
        parser.error("--self-play-interval must be positive")
    if args.render_every <= 0:
        parser.error("--render-every must be positive")
    if not args.model.is_file():
        parser.error(f"Model checkpoint not found: {args.model}")

    opponent = "self-play" if args.self_play else args.opponent
    env = VersusPuyoGymEnv(opponent=opponent)
    model = PPO.load(args.model, env=env, device=args.device)
    stats_path = args.stats or args.output.with_name(
        f"{args.output.stem}_stats.json"
    )
    callback = VersusTrainingCallback(
        stats_path=stats_path,
        opponent=opponent,
        self_play=args.self_play,
        self_play_interval=args.self_play_interval,
        requested_timesteps=args.timesteps,
        render_every=args.render_every,
        visualize=not args.no_visualizer,
    )
    try:
        if args.self_play:
            env.set_opponent_policy(snapshot_policy(model))
            remaining = args.timesteps
            while remaining:
                chunk = min(args.self_play_interval, remaining)
                model.learn(
                    total_timesteps=chunk,
                    reset_num_timesteps=False,
                    callback=callback,
                )
                remaining -= chunk
                env.set_opponent_policy(snapshot_policy(model))
        else:
            model.learn(
                total_timesteps=args.timesteps,
                reset_num_timesteps=False,
                callback=callback,
            )
        model.save(args.output)
    finally:
        callback.finalize()
        env.close()
    print(f"Saved versus-trained model to {args.output}.zip")
    print(f"Saved training statistics to {stats_path}")


if __name__ == "__main__":
    main()
