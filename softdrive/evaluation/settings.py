"""All scoring settings in one place."""

# fitness per track = progress + SPEED_BONUS * avg_speed / MAX_SPEED - CRASH_PENALTY (if crashed)
SPEED_BONUS = 0.3
CRASH_PENALTY = 0.5

# training tracks: seeds 0-9 (3 hard, 2 easy, 5 mixed)
TRAIN_SEEDS = tuple(range(0, 10))
TRAIN_MIX = ("hard",) * 3 + ("easy",) * 2 + ("mixed",) * 5

# unseen test tracks: seeds 100-119 (6 hard, 4 easy, 10 mixed) - never used for training
TEST_SEEDS = tuple(range(100, 120))
TEST_MIX = ("hard",) * 6 + ("easy",) * 4 + ("mixed",) * 10

# real-circuit test, never used for training
F1_TRACKS = ("monza", "silverstone", "spa")

# parallel scoring (Ryzen 7 7845HS: 8 cores / 16 threads, leave 2 free)
WORKERS = 14
