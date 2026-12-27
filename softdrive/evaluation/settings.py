"""All scoring settings in one place."""

# fitness per track = progress + SPEED_BONUS * avg_speed / MAX_SPEED - CRASH_PENALTY (if crashed or stalled)
SPEED_BONUS = 0.3
CRASH_PENALTY = 0.5

# training tracks: seeds 0-9 (5 hard, 3 medium, 2 easy)
TRAIN_SEEDS = tuple(range(0, 10))
TRAIN_MIX = ("hard",) * 5 + ("medium",) * 3 + ("easy",) * 2

# unseen test tracks: seeds 100-119 (10 hard, 6 medium, 4 easy) - never used for training
TEST_SEEDS = tuple(range(100, 120))
TEST_MIX = ("hard",) * 10 + ("medium",) * 6 + ("easy",) * 4

# real-circuit test, never used for training
F1_TRACKS = ("monza", "silverstone", "spa")

# parallel scoring (Ryzen 7 7845HS: 8 cores / 16 threads, leave 2 free)
WORKERS = 14
