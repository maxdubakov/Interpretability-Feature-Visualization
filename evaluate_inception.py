import argparse
from pathlib import Path

import anyio
from tqdm import tqdm

from inception_source import InceptionSource
from feature_eval import (ActivationBounds, ClaudeCodeJudge, FeatureSet, build_feature_set, judge_feature_sets,
                          pending, scores)

RESULTS_DIR = Path('results/eval')


def feature_sets(source, channels, rebuild=False):
    """Loads each channel's items, building them first when missing (or when `rebuild`)."""
    bounds = ActivationBounds.from_quantiles(source.scores())
    sets = []
    for channel in channels:
        root = RESULTS_DIR / source.layer / str(channel)
        if rebuild or not (root / 'items.jsonl').exists():
            sets.append(build_feature_set(source, channel, root, bounds))
        else:
            sets.append(FeatureSet.load(root))
    return sets


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Detection and fuzzing of InceptionV1 channel explanations.')
    parser.add_argument('channels', type=int, nargs='+')
    parser.add_argument('--layer', default='mixed4b')
    parser.add_argument('--model', default='claude-sonnet-5-5')
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--rebuild', action='store_true', help='rebuild items, discarding their judgements')
    args = parser.parse_args()

    sets = feature_sets(InceptionSource(args.layer), args.channels, args.rebuild)
    judge = ClaudeCodeJudge(args.model)
    with tqdm(total=pending(sets, judge.name), desc='judging') as bar:
        anyio.run(lambda: judge_feature_sets(judge, sets, concurrency=args.concurrency, on_done=lambda: bar.update()))

    for feature_set in sets:
        for s in scores(feature_set, judge.name):
            print(f'{s.feature:>4} {s.task:<9} {s.explanation:<12} n={s.n:<4} acc={s.accuracy:.2f} unparsed={s.unparsed}')
