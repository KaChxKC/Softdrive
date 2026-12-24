from softdrive.controllers import ReactiveDriver
from softdrive.evaluation import Evaluator, evaluate, run_episode, track_fitness, train_tracks

TRACKS = train_tracks()[:2]          # tiny: two tracks only


def test_run_episode_fields_agree():
    r = run_episode(ReactiveDriver(), TRACKS[0])
    assert r.track == TRACKS[0].name and r.time > 0
    assert r.fitness == track_fitness(r.lap_fraction, r.mean_speed, r.crashed)


def test_evaluate_averages_runs():
    s = evaluate(ReactiveDriver(), TRACKS)
    assert len(s.runs) == 2
    assert s.fitness == sum(r.fitness for r in s.runs) / 2
    assert 0 <= s.crash_rate <= 1 and 0 <= s.laps <= 1


def test_parallel_matches_one_by_one():
    drivers = [ReactiveDriver() for _ in range(3)]
    one = Evaluator(TRACKS, workers=1).score(drivers)
    with Evaluator(TRACKS, workers=2) as ev:
        par = ev.score(drivers)
    assert [s.fitness for s in par] == [s.fitness for s in one]
