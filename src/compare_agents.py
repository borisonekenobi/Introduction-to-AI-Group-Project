"""Compare the PPO and afterstate agents on identical single-player seeds."""
import argparse
import json
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO

from puyopuyo import PuyoEnv
from train_afterstate_gpu import AfterstateValueNet, get_valid_afterstates
from train_with_viz import PuyoGymWrapper

GAMMA = 0.985


def load_afterstate_policy(weights_path, device):
    network = AfterstateValueNet().to(device)
    state_dict = th.load(weights_path, map_location=device, weights_only=True)
    network.load_state_dict(state_dict)
    network.eval()

    def choose(env):
        candidates = get_valid_afterstates(env)
        boards = th.as_tensor(
            np.stack([candidate[6] for candidate in candidates]),
            dtype=th.float32,
            device=device,
        )
        metas = th.as_tensor(
            np.stack([candidate[7] for candidate in candidates]),
            dtype=th.float32,
            device=device,
        )
        rewards = np.asarray([candidate[2] for candidate in candidates])
        dones = np.asarray([candidate[3] for candidate in candidates])
        with th.no_grad():
            values = network(boards, metas).cpu().numpy()
        q_values = rewards + (1.0 - dones) * GAMMA * values
        return candidates[int(np.argmax(q_values))]

    return choose


def play_afterstate_game(policy, seed, max_moves):
    env = PuyoEnv(seed=seed, animate=False)
    longest_chain = 0
    moves = 0
    while not env.game_over and moves < max_moves:
        candidate = policy(env)
        _, env, _, _, _, chain, _, _ = candidate
        longest_chain = max(longest_chain, chain)
        moves += 1
    return env.score, longest_chain, moves


def play_ppo_game(model, seed, max_moves):
    wrapped_env = PuyoGymWrapper()
    observation, _ = wrapped_env.reset(seed=seed)
    longest_chain = 0
    moves = 0

    while not wrapped_env.env.game_over and moves < max_moves:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, _, _, info = wrapped_env.step(int(np.asarray(action).item()))
        longest_chain = max(longest_chain, info["chain"])
        moves += 1

    return wrapped_env.env.score, longest_chain, moves


def evaluate(name, play_game, seeds, max_moves):
    scores = []
    chains = []
    move_counts = []
    per_seed_results = []
    started = time.perf_counter()
    for seed in seeds:
        score, longest_chain, moves = play_game(seed, max_moves)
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
        description="Benchmark PPO and afterstate agents on identical games."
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
        default=Path("agent_comparison_results.json"),
        help="Where to save per-seed results and summary metrics.",
    )
    parser.add_argument(
        "--ppo",
        type=Path,
        default=Path(__file__).with_name("puyo_ppo_agent.zip"),
        help="Stable-Baselines3 PPO checkpoint.",
    )
    parser.add_argument(
        "--afterstate",
        type=Path,
        default=Path(__file__).with_name("puyo_afterstate_best.pt"),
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
    ppo_model = PPO.load(args.ppo, device=str(device))
    afterstate_policy = load_afterstate_policy(args.afterstate, device)

    seed_rng = random.Random(args.seed) if args.seed is not None else random.SystemRandom()
    seeds = seed_rng.sample(range(2**32), args.games)
    results = [
        evaluate(
            "PPO",
            lambda game_seed, moves: play_ppo_game(
                ppo_model, game_seed, moves
            ),
            seeds,
            args.max_moves,
        ),
        evaluate(
            "Afterstate",
            lambda game_seed, moves: play_afterstate_game(
                afterstate_policy,
                game_seed,
                moves,
            ),
            seeds,
            args.max_moves,
        ),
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
