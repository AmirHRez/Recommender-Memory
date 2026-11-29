"""Ranking metrics. `rank` is the 1-based position of the true item in the ranked candidates."""

import math
import random


def hit_at_k(rank: int, k: int) -> float:
    return float(rank <= k)


def ndcg_at_k(rank: int, k: int) -> float:
    """With a single relevant item the ideal DCG is 1, so NDCG is just the discount at its position."""
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def compute_metrics(
    ranks: list[int], ks: tuple[int, ...] = (1, 3, 5)
) -> dict[str, float]:
    """H@k for every k, N@k for k > 1 (N@1 equals H@1), as in the paper's tables."""
    if not ranks:
        return {}
    out = {}
    for k in ks:
        out[f"H@{k}"] = sum(hit_at_k(r, k) for r in ranks) / len(ranks)
        if k > 1:
            out[f"N@{k}"] = sum(ndcg_at_k(r, k) for r in ranks) / len(ranks)
    return out


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test: if there were no real difference, wins and losses would be a fair coin."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def paired_comparison(
    ranks_a: list[int], ranks_b: list[int], n_boot: int = 2000, seed: int = 0
) -> dict:
    """
    Compare method B against method A on the same users (ranks listed in the same user order).
    A win means B ranked the true item higher than A did.
    """
    wins = sum(b < a for a, b in zip(ranks_a, ranks_b))
    losses = sum(b > a for a, b in zip(ranks_a, ranks_b))
    ties = len(ranks_a) - wins - losses

    # Bootstrap 95% interval for the difference in H@1 (resample users with replacement)
    diffs = [hit_at_k(b, 1) - hit_at_k(a, 1) for a, b in zip(ranks_a, ranks_b)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_value": sign_test(wins, losses),
        "h1_diff": sum(diffs) / n,
        "h1_diff_ci": (means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]),
    }
