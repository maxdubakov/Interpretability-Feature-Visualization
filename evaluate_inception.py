import argparse
from pathlib import Path

import anyio
from tqdm import tqdm

from feature_eval.evaluate import judge_feature_sets, scores, unanswered
from feature_eval.feature_set import FeatureSet, build_feature_set
from feature_eval.judge import ClaudeCodeJudge
from feature_eval.sampling import ActivationBounds
from inception_subject import InceptionSubject

RESULTS_DIR = Path("results/eval")


def load_or_build(
    subject: InceptionSubject, channels: list[int], rebuild: bool
) -> list[FeatureSet]:
    bounds = ActivationBounds.from_quantiles(subject.scores())
    feature_sets = []
    for channel in channels:
        root = RESULTS_DIR / subject.layer / str(channel)
        if rebuild or not (root / "items.jsonl").exists():
            feature_sets.append(build_feature_set(subject, channel, root, bounds))
        else:
            feature_sets.append(FeatureSet.load(root))
    return feature_sets


def main() -> None:
    parser = argparse.ArgumentParser(description="Detection and fuzzing of InceptionV1 channels.")
    parser.add_argument("channels", type=int, nargs="+")
    parser.add_argument("--layer", default="mixed4b")
    parser.add_argument("--model", default="claude-sonnet-5-5")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--rebuild", action="store_true", help="rebuild items, deleting answers")
    args = parser.parse_args()

    feature_sets = load_or_build(InceptionSubject(args.layer), args.channels, args.rebuild)
    judge = ClaudeCodeJudge(args.model)
    total = sum(len(unanswered(feature_set, judge.name)) for feature_set in feature_sets)
    with tqdm(total=total, desc="judging") as bar:
        anyio.run(
            lambda: judge_feature_sets(
                judge, feature_sets, concurrency=args.concurrency, on_done=bar.update
            )
        )

    for feature_set in feature_sets:
        for s in scores(feature_set, judge.name):
            print(
                f"{s.feature:>4} {s.task:<9} {s.explanation:<12} n={s.n:<4} "
                f"acc={s.accuracy:.2f} unparsed={s.unparsed}"
            )


if __name__ == "__main__":
    main()
