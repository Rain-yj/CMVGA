"""Summarize test metrics for independent runs of the same experiment."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, pstdev


DEFAULT_SEEDS = (2025, 2026, 2027)
METRICS = ('AUC', 'AP', 'acc', 'sen', 'pre', 'spe', 'f1', 'mcc')


def aggregate_runs(runs, expected_seeds=DEFAULT_SEEDS):
    """Give each expected seed equal weight, using population SD across runs."""
    seeds = list(expected_seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Expected at least one seed, with no duplicates.')

    by_seed = {}
    for run in runs:
        seed = run.get('seed')
        if type(seed) is not int or seed not in seeds:
            raise ValueError(f'Unexpected or missing seed: {seed!r}. Expected {seeds}.')
        if seed in by_seed:
            raise ValueError(f'Duplicate run for seed {seed}.')
        metrics = run.get('test_results', run.get('test'))
        if not isinstance(metrics, dict):
            raise ValueError(f'Seed {seed} has no test metrics.')
        for key in METRICS:
            value = metrics.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f'Seed {seed} has a missing or invalid test metric: {key}.')
        by_seed[seed] = metrics

    missing = [seed for seed in seeds if seed not in by_seed]
    if missing:
        raise ValueError(f'Missing runs for seeds {missing}.')

    values = {key: [by_seed[seed][key] for seed in seeds] for key in METRICS}
    return {
        'n_runs': len(seeds),
        'seeds': seeds,
        'mean': {key: fmean(scores) for key, scores in values.items()},
        'std': {key: pstdev(scores) for key, scores in values.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path,
                        help='One model or variant directory with a results.json or metrics.json in each run folder.')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS,
                        help='Expected independent seeds (default: 2025 2026 2027).')
    args = parser.parse_args()
    paths = sorted(args.experiment.glob('*/metrics.json')) + sorted(args.experiment.glob('*/results.json'))
    if not paths:
        parser.error(f'No per-run result files found under {args.experiment}.')
    try:
        runs = [json.loads(path.read_text(encoding='utf-8')) for path in paths]
        if any(not isinstance(run, dict) for run in runs):
            raise ValueError('Each result file must contain one run object.')
        summary = aggregate_runs(runs, args.seeds)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
