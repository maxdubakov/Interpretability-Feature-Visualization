from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
import logging

import anyio

from .judge import Judge
from .prompts import SYSTEM_PROMPT, build_prompt, parse_answer
from .tasks import TASKS, ExplanationKind, FeatureSet, Item, Task

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Judgement:
    item: str
    explanation: ExplanationKind
    answer: str
    prediction: bool | None
    label: bool

    @property
    def correct(self) -> bool:
        return self.prediction == self.label


def load_judgements(feature_set: FeatureSet, judge_name: str) -> list[Judgement]:
    path = feature_set.judgements_path(judge_name)
    if not path.exists():
        return []
    with open(path) as f:
        return [Judgement(**json.loads(line)) for line in f]


async def judge_feature_sets(
    judge: Judge,
    feature_sets: Sequence[FeatureSet],
    kinds: Sequence[ExplanationKind] = tuple(ExplanationKind),
    concurrency: int = 8,
    on_done: Callable[[], None] | None = None,
) -> None:
    """Asks every (item, explanation) question not yet answered, appending answers as they finish.

    Already-answered questions are skipped, so an interrupted run resumes where it stopped. A
    question whose judge call keeps failing is logged and left unanswered for the next run.
    """
    limiter = anyio.CapacityLimiter(concurrency)

    async def judge_one(feature_set: FeatureSet, item: Item, kind: ExplanationKind, out) -> None:
        async with limiter:
            try:
                answer = await judge(SYSTEM_PROMPT, build_prompt(feature_set, item, kind))
            except Exception:
                logger.exception("judge failed on %s %s %s", feature_set.feature, item.id, kind)
                return
        judgement = Judgement(item.id, kind, answer, parse_answer(answer), item.label)
        out.write(json.dumps(asdict(judgement)) + "\n")
        out.flush()
        if on_done is not None:
            on_done()

    with ExitStack() as files:
        async with anyio.create_task_group() as group:
            for feature_set in feature_sets:
                done = {(j.item, j.explanation) for j in load_judgements(feature_set, judge.name)}
                path = feature_set.judgements_path(judge.name)
                path.parent.mkdir(exist_ok=True)
                out = files.enter_context(open(path, "a"))
                for kind in kinds:
                    for item in feature_set.items:
                        if (item.id, kind) not in done:
                            group.start_soon(judge_one, feature_set, item, kind, out)


def pending(
    feature_sets: Sequence[FeatureSet],
    judge_name: str,
    kinds: Sequence[ExplanationKind] = tuple(ExplanationKind),
) -> int:
    total = 0
    for feature_set in feature_sets:
        done = {(j.item, j.explanation) for j in load_judgements(feature_set, judge_name)}
        total += sum((item.id, kind) not in done for kind in kinds for item in feature_set.items)
    return total


@dataclass(frozen=True)
class Score:
    feature: int
    task: Task
    explanation: ExplanationKind
    n: int
    accuracy: float
    unparsed: int


def scores(feature_set: FeatureSet, judge_name: str) -> list[Score]:
    """Accuracy per task and explanation; an answer without yes or no counts as wrong."""
    tasks = {item.id: item.task for item in feature_set.items}
    judgements = load_judgements(feature_set, judge_name)
    result = []
    for task in TASKS:
        for kind in ExplanationKind:
            group = [j for j in judgements if j.explanation == kind and tasks[j.item] == task]
            if group:
                result.append(
                    Score(
                        feature_set.feature,
                        task,
                        kind,
                        len(group),
                        sum(j.correct for j in group) / len(group),
                        sum(j.prediction is None for j in group),
                    )
                )
    return result
