"""Fine-tune an afterstate value model through versus self-play."""
import argparse
import copy
import json
import random
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch as th
import torch.nn as nn
import torch.optim as optim

from puyopuyo import HEIGHT, WIDTH, PuyoEnv, PuyoVersusMatch
from train_afterstate_gpu import (
    AfterstateValueNet,
    PLACEMENTS,
    encode_afterstate,
    get_valid_afterstates,
)


class AfterstateVersusTrainer:
    def __init__(
        self,
        model_path,
        output_path,
        stats_path,
        total_steps,
        opponent="self-play",
        self_play_interval=50_000,
        render_every=500,
        visualize=True,
        device="auto",
        seed=None,
        batch_size=512,
        warmup_steps=4096,
        target_update_interval=1000,
    ):
        self.device = th.device(
            "cuda" if device == "auto" and th.cuda.is_available()
            else "cpu" if device == "auto"
            else device
        )
        self.model_path = Path(model_path)
        self.opponent = opponent
        self.self_play_interval = self_play_interval
        self.total_steps = total_steps
        self.render_every = render_every
        self.visualize = visualize
        self.seed = seed
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.target_update_interval = target_update_interval
        self.output_path = Path(output_path)
        self.stats_path = Path(stats_path)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.online_net = AfterstateValueNet().to(self.device)
        state_dict = th.load(model_path, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(state_dict)
        self.target_net = AfterstateValueNet().to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.opponent_net = AfterstateValueNet().to(self.device)
        self.opponent_net.load_state_dict(self.online_net.state_dict())
        self.opponent_net.eval()
        for parameter in self.opponent_net.parameters():
            parameter.requires_grad_(False)

        self.optimizer = optim.AdamW(
            self.online_net.parameters(), lr=2.5e-4, weight_decay=1e-5
        )
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer = deque(maxlen=120_000)
        self.gamma = 0.985
        self.global_step = 0
        self.episode_count = 0
        self.results = {"win": 0, "loss": 0, "draw": 0}
        self.score_totals = [0, 0]
        self.garbage_sent_totals = [0, 0]
        self.garbage_received_totals = [0, 0]
        self.episode_reward_total = 0.0
        self.loss_total = 0.0
        self.update_count = 0
        self.last_loss = 0.0
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.episode_scores = [0, 0]
        self.episode_sent = [0, 0]
        self.episode_received = [0, 0]
        self.episode_reward = [0.0, 0.0]
        self.episode_moves = 0
        self.last_candidate_values = None
        self.last_chosen = [0, 0]
        self.running = True
        self.pygame = None
        self.screen = None
        self.font = None
        self.small_font = None

    def _snapshot_opponent(self):
        self.opponent_net.load_state_dict(self.online_net.state_dict())
        self.opponent_net.eval()

    def _select_candidate(self, env, net, epsilon):
        candidates = get_valid_afterstates(env)
        if not candidates:
            raise RuntimeError("No valid placements found for a live player.")

        boards = th.as_tensor(
            np.stack([candidate[6] for candidate in candidates]),
            dtype=th.float32,
            device=self.device,
        )
        metas = th.as_tensor(
            np.stack([candidate[7] for candidate in candidates]),
            dtype=th.float32,
            device=self.device,
        )
        with th.no_grad():
            values = net(boards, metas).detach().cpu().numpy()

        q_values = np.asarray([
            candidate[2] + self.gamma * (not candidate[3]) * value
            for candidate, value in zip(candidates, values)
        ])
        if self.rng.random() < epsilon:
            chosen = self.rng.randrange(len(candidates))
        else:
            chosen = int(np.argmax(q_values))
        return candidates[chosen], q_values, chosen

    @staticmethod
    def _place_action(env, action_idx):
        target_x, target_rot = PLACEMENTS[action_idx]
        while env.current and env.current["rotation"] != target_rot:
            if not env._rotate(1):
                break
        while env.current and env.current["x"] != target_x:
            dx = 1 if target_x > env.current["x"] else -1
            if not env._move(dx, 0):
                break

    def _optimize(self):
        if len(self.replay_buffer) < max(self.warmup_steps, self.batch_size):
            return

        batch = self.rng.sample(self.replay_buffer, self.batch_size)
        boards = th.as_tensor(
            np.stack([item[0] for item in batch]),
            dtype=th.float32, device=self.device,
        )
        metas = th.as_tensor(
            np.stack([item[1] for item in batch]),
            dtype=th.float32, device=self.device,
        )
        rewards = th.as_tensor(
            [item[2] for item in batch], dtype=th.float32, device=self.device
        )
        next_boards = th.as_tensor(
            np.stack([item[3] for item in batch]),
            dtype=th.float32, device=self.device,
        )
        next_metas = th.as_tensor(
            np.stack([item[4] for item in batch]),
            dtype=th.float32, device=self.device,
        )
        dones = th.as_tensor(
            [item[5] for item in batch], dtype=th.float32, device=self.device
        )

        predictions = self.online_net(boards, metas)
        with th.no_grad():
            next_values = self.target_net(next_boards, next_metas)
            targets = rewards + (1.0 - dones) * self.gamma * next_values

        loss = self.loss_fn(predictions, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 2.0)
        self.optimizer.step()
        self.last_loss = float(loss.detach().item())
        self.loss_total += self.last_loss
        self.update_count += 1

    def _new_match(self, episode):
        match_seed = None if self.seed is None else self.seed + episode
        match = PuyoVersusMatch(seed=match_seed)
        self.episode_scores = [0, 0]
        self.episode_sent = [0, 0]
        self.episode_received = [0, 0]
        self.episode_reward = [0.0, 0.0]
        self.episode_moves = 0
        return match

    def _play_step(self, match, epsilon):
        before_states = [encode_afterstate(player) for player in match.players]
        learner, learner_values, learner_choice = self._select_candidate(
            match.players[0], self.online_net, epsilon
        )
        if self.opponent == "self-play":
            rival_net = self.opponent_net
            rival_epsilon = 0.0
        elif self.opponent == "greedy":
            rival_net = self.online_net
            rival_epsilon = 0.0
        else:
            rival_net = self.online_net
            rival_epsilon = 1.0
        rival, rival_values, rival_choice = self._select_candidate(
            match.players[1], rival_net, rival_epsilon
        )
        selected = (learner, rival)
        self.last_candidate_values = (learner_values, rival_values)
        self.last_chosen = [learner_choice, rival_choice]

        self._place_action(match.players[0], learner[0])
        self._place_action(match.players[1], rival[0])
        _, _, done, info = match.step(("drop", "drop"))
        after_states = [encode_afterstate(player) for player in match.players]

        for player in range(2):
            sent = info["garbage_sent"][player]
            received = info["garbage_sent"][1 - player]
            reward = selected[player][2] + 2.0 * sent - received
            if done:
                if match.winner == -1:
                    reward = 0.0
                else:
                    reward += 100.0 if match.winner == player else -100.0
            self.replay_buffer.append((
                before_states[player][0],
                before_states[player][1],
                float(reward),
                after_states[player][0],
                after_states[player][1],
                float(done),
            ))
            self.episode_scores[player] += info["score_gained"][player]
            self.episode_sent[player] += sent
            self.episode_received[player] += received
            self.episode_reward[player] += reward
        self.episode_moves += 1
        return done

    def _finish_episode(self, match):
        if match.winner == -1:
            result = "draw"
        elif match.winner == 0:
            result = "win"
        else:
            result = "loss"
        self.results[result] += 1
        self.episode_count += 1
        for player in range(2):
            self.score_totals[player] += self.episode_scores[player]
            self.garbage_sent_totals[player] += self.episode_sent[player]
            self.garbage_received_totals[player] += self.episode_received[player]
        self.episode_reward_total += self.episode_reward[0]

    def _summary(self):
        episodes = self.episode_count
        wins = self.results["win"]
        return {
            "timesteps": self.global_step,
            "completed_episodes": episodes,
            "wins": wins,
            "losses": self.results["loss"],
            "draws": self.results["draw"],
            "win_rate": wins / episodes if episodes else 0.0,
            "mean_player_score": self.score_totals[0] / episodes if episodes else 0.0,
            "mean_opponent_score": self.score_totals[1] / episodes if episodes else 0.0,
            "mean_garbage_sent": (
                self.garbage_sent_totals[0] / episodes if episodes else 0.0
            ),
            "mean_garbage_received": (
                self.garbage_received_totals[0] / episodes if episodes else 0.0
            ),
            "mean_episode_reward": (
                self.episode_reward_total / episodes if episodes else 0.0
            ),
            "gradient_updates": self.update_count,
            "mean_loss": self.loss_total / self.update_count if self.update_count else 0.0,
            "last_loss": self.last_loss,
        }

    def _write_outputs(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_model = self.output_path.with_suffix(
            self.output_path.suffix + ".tmp"
        )
        th.save(self.online_net.state_dict(), temporary_model)
        temporary_model.replace(self.output_path)

        self.stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats = {
            "started_at": self.started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "configuration": {
                "input_model": str(self.model_path),
                "opponent": self.opponent,
                "self_play_interval": (
                    self.self_play_interval if self.opponent == "self-play" else None
                ),
                "requested_steps": self.total_steps,
                "device": str(self.device),
            },
            "summary": self._summary(),
        }
        temporary_stats = self.stats_path.with_suffix(
            self.stats_path.suffix + ".tmp"
        )
        with temporary_stats.open("w", encoding="utf-8") as file:
            json.dump(stats, file, indent=2)
            file.write("\n")
        temporary_stats.replace(self.stats_path)

    def _open_visualizer(self):
        if not self.visualize:
            return
        import pygame

        self.pygame = pygame
        pygame.init()
        pygame.display.set_caption("Afterstate Versus Training")
        self.screen = pygame.display.set_mode((760, 500))
        self.font = pygame.font.SysFont("consolas", 19, bold=True)
        self.small_font = pygame.font.SysFont("consolas", 14)

    def _draw_board(self, env, left, label):
        cell = 23
        top = 105
        colors = {
            None: (42, 46, 58),
            "R": (230, 75, 75),
            "G": (70, 190, 100),
            "B": (75, 130, 235),
            "Y": (245, 210, 65),
            "X": (155, 155, 165),
        }
        self.screen.blit(self.font.render(label, True, (240, 240, 250)), (left, 65))
        self.pygame.draw.rect(
            self.screen, (95, 105, 125),
            (left - 3, top - 3, WIDTH * cell + 6, HEIGHT * cell + 6), 2
        )
        for y in range(HEIGHT):
            for x in range(WIDTH):
                color = colors[env.board[y][x]]
                self.pygame.draw.rect(
                    self.screen, color,
                    (left + x * cell, top + y * cell, cell - 2, cell - 2),
                    border_radius=4,
                )
        if env.current and not env.game_over:
            for (x, y), color in zip(
                env._cells(env.current["x"], env.current["y"], env.current["rotation"]),
                env.current["colors"],
            ):
                self.pygame.draw.circle(
                    self.screen,
                    colors[color],
                    (left + x * cell + cell // 2, top + y * cell + cell // 2),
                    cell // 2 - 2,
                )
        trash = sum(cell == "X" for row in env.board for cell in row)
        status = f"Score {env.score} | Chain {env.chain} | Trash {trash}"
        self.screen.blit(
            self.small_font.render(status, True, (215, 220, 230)),
            (left, top + HEIGHT * cell + 9),
        )

    def _render(self, match, epsilon):
        if self.pygame is None:
            return
        for event in self.pygame.event.get():
            if event.type == self.pygame.QUIT:
                self.running = False
                return
        self.screen.fill((18, 20, 27))
        title = self.font.render(
            f"Afterstate Versus | Step {self.global_step:,} | Episode {self.episode_count}",
            True, (120, 200, 255),
        )
        self.screen.blit(title, (25, 20))
        self._draw_board(match.players[0], 95, "LEARNER")
        self._draw_board(match.players[1], 420, "OPPONENT")
        summary = self._summary()
        footer = (
            f"W/L/D {summary['wins']}/{summary['losses']}/{summary['draws']}  "
            f"Win {summary['win_rate']:.1%}  Epsilon {epsilon:.3f}  "
            f"Loss {self.last_loss:.3f}"
        )
        self.screen.blit(
            self.small_font.render(footer, True, (220, 225, 235)), (25, 455)
        )
        self.pygame.display.flip()

    def train(self):
        self.online_net.train()
        self._open_visualizer()
        match = self._new_match(0)
        episode = 0
        epsilon = 0.10
        try:
            while self.global_step < self.total_steps and self.running:
                epsilon = max(0.02, 0.10 * (0.999995 ** self.global_step))
                done = self._play_step(match, epsilon)
                self.global_step += 1
                self._optimize()

                if self.global_step % self.target_update_interval == 0:
                    self.target_net.load_state_dict(self.online_net.state_dict())
                    self.target_net.eval()
                if (
                    self.opponent == "self-play"
                    and self.global_step % self.self_play_interval == 0
                ):
                    self._snapshot_opponent()

                if done:
                    self._finish_episode(match)
                    episode += 1
                    if self.episode_count % 25 == 0:
                        summary = self._summary()
                        print(
                            f"Steps {self.global_step:8,d} | "
                            f"Episodes {self.episode_count:5,d} | "
                            f"W/L/D {summary['wins']}/{summary['losses']}/"
                            f"{summary['draws']} | Win {summary['win_rate']:.1%} | "
                            f"Mean score {summary['mean_player_score']:.1f} | "
                            f"Eps {epsilon:.3f}"
                        )
                    match = self._new_match(episode)

                if self.global_step % self.render_every == 0:
                    self._render(match, epsilon)
        finally:
            self._write_outputs()
            if self.pygame is not None:
                self.pygame.quit()


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune the existing afterstate model in versus play."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).with_name("puyo_afterstate_final.pt"),
        help="AfterstateValueNet state-dict checkpoint.",
    )
    parser.add_argument(
        "--opponent",
        choices=("self-play", "greedy", "random"),
        default="self-play",
    )
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--self-play-interval", type=int, default=50_000)
    parser.add_argument("--output", type=Path, default=Path("puyo_afterstate_versus.pt"))
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--render-every", type=int, default=500)
    parser.add_argument("--no-visualizer", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Afterstate checkpoint not found: {args.model}")
    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    if args.self_play_interval <= 0 or args.render_every <= 0:
        parser.error("--self-play-interval and --render-every must be positive")
    if args.device != "auto" and args.device != "cpu" and not args.device.startswith("cuda"):
        parser.error("--device must be auto, cpu, or a CUDA device such as cuda:0")

    stats_path = args.stats or args.output.with_name(
        f"{args.output.stem}_stats.json"
    )
    trainer = AfterstateVersusTrainer(
        model_path=args.model,
        output_path=args.output,
        stats_path=stats_path,
        total_steps=args.timesteps,
        opponent=args.opponent,
        self_play_interval=args.self_play_interval,
        render_every=args.render_every,
        visualize=not args.no_visualizer,
        device=args.device,
        seed=args.seed,
    )
    trainer.train()
    print(f"Saved versus-trained afterstate model to {args.output}")
    print(f"Saved training statistics to {stats_path}")


if __name__ == "__main__":
    main()
