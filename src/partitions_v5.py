"""
partitions_v5.py -- random known/unknown class partitions (replaces the 3 hand-made ones).

Why: with seeds that do not change the class partition, the effective sample size
is the number of partitions. Use >= 10 random partitions per dataset and treat the
partition (not the seed) as the unit of replication.

Usage
-----
parts = sample_partitions(
    train_counts, test_counts, benign="Normal",
    n_partitions=12, seed=2026,
    n_unknown_range=(3, 6),          # how many attack classes become unknown
    min_known_train=200,             # every known class needs enough training rows
    min_known_test_attack=1,         # >=1 known ATTACK class must exist in the test window
    min_unknown_test=300,            # total unknown test rows
    min_per_unknown_test=1,          # every unknown class must be present in test
)
# -> list of dict(known=[...], unknown=[...], openness=float)
"""
import itertools
import numpy as np


def _openness(n_known, n_unknown):
    # Scheirer et al. openness, using class counts
    return 1.0 - np.sqrt(2.0 * n_known / (n_known + (n_known + n_unknown)))


def sample_partitions(train_counts, test_counts, benign, n_partitions=12, seed=2026,
                      n_unknown_range=(3, 6), min_known_train=200,
                      min_known_test_attack=1, min_unknown_test=300,
                      min_per_unknown_test=1, max_tries=20000, max_jaccard=0.6):
    rng = np.random.RandomState(seed)
    labels = sorted(set(train_counts) | set(test_counts))
    attacks = [c for c in labels if c != benign]
    out, seen = [], set()

    def jaccard(a, b):
        a, b = set(a), set(b)
        return len(a & b) / max(1, len(a | b))

    tries = 0
    while len(out) < n_partitions and tries < max_tries:
        tries += 1
        k_unk = rng.randint(n_unknown_range[0], n_unknown_range[1] + 1)
        if k_unk >= len(attacks):
            continue
        unknown = sorted(rng.choice(attacks, size=k_unk, replace=False).tolist())
        key = tuple(unknown)
        if key in seen:
            continue
        known = [c for c in labels if c not in unknown]

        # constraints -------------------------------------------------------
        if benign not in known:
            continue
        if any(train_counts.get(c, 0) < min_known_train for c in known):
            continue
        # unknown classes must exist in the test window (and not leak via train
        # is irrelevant: they are simply excluded from training)
        if any(test_counts.get(c, 0) < min_per_unknown_test for c in unknown):
            continue
        if sum(test_counts.get(c, 0) for c in unknown) < min_unknown_test:
            continue
        known_att_test = [c for c in known if c != benign and test_counts.get(c, 0) > 0]
        if len(known_att_test) < min_known_test_attack:
            continue
        if any(jaccard(unknown, p["unknown"]) > max_jaccard for p in out):
            continue
        seen.add(key)
        out.append(dict(known=known, unknown=unknown,
                        openness=float(_openness(len(known), len(unknown))),
                        n_known_attack_in_test=len(known_att_test)))
    if len(out) < n_partitions:
        print(f"[partitions_v5] WARNING: only {len(out)}/{n_partitions} partitions "
              f"satisfy the constraints; relax max_jaccard or support thresholds.")
    return out


def as_runner_parts(partitions):
    """Convert to the [(known, unknown), ...] format used by run_audit_v4.run_dataset."""
    return [(p["known"], p["unknown"]) for p in partitions]
