"""
Headless benchmark for Puyo Puyo agents.

Compares a random-placement baseline against the trained afterstate value
network using one-ply and three-ply search on identical seeds, and reports
score and chain statistics.

Usage:
    python evaluate_agent.py
    python evaluate_agent.py --games 50 --seed 1000 --weights puyo_afterstate_best.pt

Does not modify any existing module; it only imports from them.
"""
import argparse
import os
import random
import statistics
import time

import numpy as np
import torch as th

from environments.puyo_env import PuyoEnv
from training.afterstate.train_afterstate import (
    AfterstateValueNet,
    choose_afterstate_move,
    get_valid_afterstates,
)

GAMMA = 0.985


def random_policy(candidates, rng, env):
    """Pick any valid placement uniformly at random."""
    return rng.choice(candidates)


def load_afterstate_network(weights_path, device):
    net = AfterstateValueNet().to(device)
    net.load_state_dict(
        th.load(weights_path, map_location=device, weights_only=True)
    )
    net.eval()
    return net


def make_afterstate_policy(net, device):
    """Greedy 1-ply policy: argmax of r + gamma * V(s')."""
    def policy(candidates, rng, env):
        boards = th.as_tensor(np.stack([c[6] for c in candidates]), device=device)
        metas = th.as_tensor(np.stack([c[7] for c in candidates]), device=device)
        rewards = np.array([c[2] for c in candidates], dtype=np.float32)
        dones = np.array([c[3] for c in candidates], dtype=np.float32)
        with th.no_grad():
            values = net(boards, metas).cpu().numpy()
        q = rewards + (1.0 - dones) * GAMMA * values
        return candidates[int(np.argmax(q))]

    return policy


def make_afterstate_3ply_policy(net, device, beam_width=4):
    """Use the shared three-ply beam search to select a placement."""
    def policy(candidates, rng, env):
        candidate, _, _, _ = choose_afterstate_move(
            net,
            env,
            device,
            gamma=GAMMA,
            beam_width=beam_width,
            initial_candidates=candidates,
        )
        return candidate

    return policy


def play_game(policy, seed, max_moves):
    """Play one full game; return (score, longest_chain, moves)."""
    env = PuyoEnv(seed=seed, animate=False)
    rng = random.Random(seed)
    longest_chain = 0
    moves = 0

    while not env.game_over and moves < max_moves:
        candidates = get_valid_afterstates(env)
        # candidate = (action_idx, sim_env, reward, done, score, chain, board, meta)
        _, env, _, _, _, chain, _, _ = policy(candidates, rng, env)
        longest_chain = max(longest_chain, chain)
        moves += 1

    return env.score, longest_chain, moves


def evaluate(name, policy, games, base_seed, max_moves):
    scores, chains, move_counts = [], [], []
    start = time.time()
    for i in range(games):
        score, chain, moves = play_game(policy, base_seed + i, max_moves)
        scores.append(score)
        chains.append(chain)
        move_counts.append(moves)
    return {
        "name": name,
        "mean": statistics.mean(scores),
        "median": statistics.median(scores),
        "max": max(scores),
        "min": min(scores),
        "best_chain": max(chains),
        "avg_moves": statistics.mean(move_counts),
        "seconds": time.time() - start,
    }


def print_report(results, games):
    print(f"\nResults over {games} games (identical seeds per agent)")
    print("-" * 86)
    print(f"{'Agent':<22}{'Mean':>10}{'Median':>10}{'Max':>10}{'Min':>8}"
          f"{'BestChain':>11}{'AvgMoves':>10}{'Time(s)':>9}")
    print("-" * 86)
    for r in results:
        print(f"{r['name']:<22}{r['mean']:>10.1f}{r['median']:>10.1f}{r['max']:>10}"
              f"{r['min']:>8}{r['best_chain']:>11}{r['avg_moves']:>10.1f}{r['seconds']:>9.1f}")
    print("-" * 86)


def main():
    parser = argparse.ArgumentParser(description="Benchmark Puyo Puyo agents headlessly.")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="Base seed; game i uses seed+i.")
    parser.add_argument("--max-moves", type=int, default=500,
                        help="Cap per game so strong agents can't run forever.")
    parser.add_argument("--weights", default="../models/puyo_afterstate_best.pt")
    parser.add_argument(
        "--beam-width",
        type=int,
        default=4,
        help="Branch width for the 3-ply afterstate search.",
    )
    args = parser.parse_args()
    if args.games <= 0 or args.max_moves <= 0 or args.beam_width <= 0:
        parser.error("--games, --max-moves, and --beam-width must be positive")

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    results = [evaluate("Random placement", random_policy, args.games, args.seed, args.max_moves)]

    if os.path.exists(args.weights):
        net = load_afterstate_network(args.weights, device)
        one_ply_policy = make_afterstate_policy(net, device)
        three_ply_policy = make_afterstate_3ply_policy(
            net, device, beam_width=args.beam_width
        )
        results.append(evaluate(
            "Afterstate (1-ply)", one_ply_policy,
            args.games, args.seed, args.max_moves
        ))
        results.append(evaluate(
            f"Afterstate (3-ply, beam {args.beam_width})", three_ply_policy,
            args.games, args.seed, args.max_moves
        ))
    else:
        print(f"Weights '{args.weights}' not found; skipping trained agent.")

    print_report(results, args.games)


if __name__ == "__main__":
    main()
