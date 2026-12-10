"""Detection and fuzzing evaluation of feature explanations with a VLM judge.

Self-contained: depends on numpy, torch, Pillow and anyio (plus claude-agent-sdk for
ClaudeCodeJudge), never on the host repo. A host implements `FeatureSource` for its model.
"""

from .evaluate import Judgement, Score, judge_feature_sets, load_judgements, pending, scores
from .judge import ClaudeCodeJudge, Judge
from .prompts import SYSTEM_PROMPT, Picture, Text, build_prompt, parse_answer
from .regions import draw_contour, iou, pick_decoy, region
from .sampling import ActivationBounds, decile_pools, inactive_pool, top_examples
from .source import FeatureSource
from .tasks import TASKS, EvalConfig, ExplanationKind, FeatureSet, Item, build_feature_set

__all__ = [
    "TASKS",
    "SYSTEM_PROMPT",
    "ActivationBounds",
    "ClaudeCodeJudge",
    "EvalConfig",
    "ExplanationKind",
    "FeatureSet",
    "FeatureSource",
    "Item",
    "Judge",
    "Judgement",
    "Picture",
    "Score",
    "Text",
    "build_feature_set",
    "build_prompt",
    "decile_pools",
    "draw_contour",
    "inactive_pool",
    "iou",
    "judge_feature_sets",
    "load_judgements",
    "parse_answer",
    "pending",
    "pick_decoy",
    "region",
    "scores",
    "top_examples",
]
