"""
Headless benchmark for Puyo Puyo agents.

Compares a random-placement baseline against the trained afterstate value
network on identical seeds, and reports score and chain statistics.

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

from puyo_env import PuyoEnv
from train_afterstate_gpu import AfterstateValueNet, get_valid_afterstates

GAMMA = 0.985


def random_policy(candidates, rng):
    """Pick any valid placement uniformly at random."""
    return rng.choice(candidates)


def make_afterstate_policy(weights_path, device):
    """Greedy 1-ply policy: argmax of r + gamma * V(s')."""
    net = AfterstateValueNet().to(device)
    net.load_state_dict(th.load(weights_path, map_location=device))
    net.eval()

    def policy(candidates, rng):
        boards = th.as_tensor(np.stack([c[6] for c in candidates]), device=device)
        metas = th.as_tensor(np.stack([c[7] for c in candidates]), device=device)
        rewards = np.array([c[2] for c in candidates], dtype=np.float32)
        dones = np.array([c[3] for c in candidates], dtype=np.float32)
        with th.no_grad():
            values = net(boards, metas).cpu().numpy()
        q = rewards + (1.0 - dones) * GAMMA * values
        return candidates[int(np.argmax(q))]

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
        _, env, _, _, _, chain, _, _ = policy(candidates, rng)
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
    parser.add_argument("--max-moves", type=int, default=2000,
                        help="Cap per game so strong agents can't run forever.")
    parser.add_argument("--weights", default="puyo_afterstate_best.pt")
    args = parser.parse_args()

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    results = [evaluate("Random placement", random_policy, args.games, args.seed, args.max_moves)]

    if os.path.exists(args.weights):
        policy = make_afterstate_policy(args.weights, device)
        results.append(evaluate("Afterstate (1-ply)", policy, args.games, args.seed, args.max_moves))
    else:
        print(f"Weights '{args.weights}' not found; skipping trained agent.")

    print_report(results, args.games)


if __name__ == "__main__":
    main()