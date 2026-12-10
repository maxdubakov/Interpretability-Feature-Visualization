import anyio

from feature_eval.evaluate import judge_feature_sets, scores, unanswered
from feature_eval.feature_set import ExplanationKind
from feature_eval.prompts import Picture


# Answers from the labels, which it finds through the test image, the prompt's last picture.
class OracleJudge:
    name = "oracle"

    def __init__(self, feature_set, answer_for=None):
        self.labels = {feature_set.image(item): item.label for item in feature_set.items}
        self.answer_for = answer_for
        self.calls = 0

    async def __call__(self, system_prompt, prompt):
        self.calls += 1
        test_image = [part.path for part in prompt if isinstance(part, Picture)][-1]
        if self.answer_for is not None:
            return self.answer_for(test_image)
        return "Yes" if self.labels[test_image] else "No"


def test_a_judge_that_knows_the_labels_scores_1_and_a_rerun_asks_nothing(feature_set):
    oracle = OracleJudge(feature_set)

    anyio.run(judge_feature_sets, oracle, [feature_set])
    anyio.run(judge_feature_sets, oracle, [feature_set])

    assert oracle.calls == 4 * (24 + 20)
    assert [(s.task, s.explanation, s.n, s.accuracy) for s in scores(feature_set, "oracle")] == [
        ("detection", ExplanationKind.RANDOM_FV, 24, 1.0),
        ("detection", ExplanationKind.FV, 24, 1.0),
        ("detection", ExplanationKind.EXAMPLES, 24, 1.0),
        ("detection", ExplanationKind.FV_AND_EXAMPLES, 24, 1.0),
        ("fuzzing", ExplanationKind.RANDOM_FV, 20, 1.0),
        ("fuzzing", ExplanationKind.FV, 20, 1.0),
        ("fuzzing", ExplanationKind.EXAMPLES, 20, 1.0),
        ("fuzzing", ExplanationKind.FV_AND_EXAMPLES, 20, 1.0),
    ]


def test_an_answer_without_yes_or_no_counts_as_wrong(feature_set):
    undecided = OracleJudge(feature_set, answer_for=lambda _: "It is hard to say.")

    anyio.run(judge_feature_sets, undecided, [feature_set], [ExplanationKind.FV])

    assert [(s.task, s.accuracy, s.unparsed) for s in scores(feature_set, "oracle")] == [
        ("detection", 0.0, 24),
        ("fuzzing", 0.0, 20),
    ]


def test_a_question_whose_call_fails_is_left_for_the_next_run(feature_set):
    def fail_on_fuzzing(test_image):
        if test_image.parent.name == "fuzzing":
            raise ConnectionError("CLI exited")
        return "yes"

    anyio.run(
        judge_feature_sets,
        OracleJudge(feature_set, fail_on_fuzzing),
        [feature_set],
        [ExplanationKind.FV],
    )
    left = unanswered(feature_set, "oracle", [ExplanationKind.FV])
    anyio.run(judge_feature_sets, OracleJudge(feature_set), [feature_set], [ExplanationKind.FV])

    assert [item.task for item, _ in left] == ["fuzzing"] * 20
    assert unanswered(feature_set, "oracle", [ExplanationKind.FV]) == []
