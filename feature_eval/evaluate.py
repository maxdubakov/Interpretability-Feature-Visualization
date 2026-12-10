from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
import logging

import anyio

from .feature_set import TASKS, ExplanationKind, FeatureSet, Item, Task
from .judge import Judge
from .prompts import SYSTEM_PROMPT, build_prompt, parse_answer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Judgement:
    item: str
    explanation: ExplanationKind
    answer: str
    prediction: bool | None  # None when the answer has neither yes nor no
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


def unanswered(
    feature_set: FeatureSet,
    judge_name: str,
    kinds: Sequence[ExplanationKind] = tuple(ExplanationKind),
) -> list[tuple[Item, ExplanationKind]]:
    done = {(j.item, j.explanation) for j in load_judgements(feature_set, judge_name)}
    return [
        (item, kind) for kind in kinds for item in feature_set.items if (item.id, kind) not in done
    ]


# Answers are appended as they arrive, so an interrupted run resumes where it stopped. A question
# whose judge call fails is logged and left for the next run.
async def judge_feature_sets(
    judge: Judge,
    feature_sets: Sequence[FeatureSet],
    kinds: Sequence[ExplanationKind] = tuple(ExplanationKind),
    concurrency: int = 8,
    on_done: Callable[[], None] | None = None,
) -> None:
    limiter = anyio.CapacityLimiter(concurrency)

    async def judge_one(feature_set: FeatureSet, item: Item, kind: ExplanationKind, out) -> None:
        async with limiter:
            try:
                answer = await judge(SYSTEM_PROMPT, build_prompt(feature_set, item, kind))
            except Exception:
                log.exception("judge failed on %s %s %s", feature_set.feature, item.id, kind)
                return
        judgement = Judgement(item.id, kind, answer, parse_answer(answer), item.label)
        out.write(json.dumps(asdict(judgement)) + "\n")
        out.flush()
        if on_done is not None:
            on_done()

    with ExitStack() as files:
        async with anyio.create_task_group() as group:
            for feature_set in feature_sets:
                questions = unanswered(feature_set, judge.name, kinds)
                path = feature_set.judgements_path(judge.name)
                path.parent.mkdir(exist_ok=True)
                out = files.enter_context(open(path, "a"))
                for item, kind in questions:
                    group.start_soon(judge_one, feature_set, item, kind, out)


@dataclass(frozen=True)
class Score:
    feature: int
    task: Task
    explanation: ExplanationKind
    n: int
    accuracy: float  # an unparsed answer counts as wrong
    unparsed: int


def scores(feature_set: FeatureSet, judge_name: str) -> list[Score]:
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
