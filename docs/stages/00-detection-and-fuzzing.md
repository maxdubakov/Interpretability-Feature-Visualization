# Stage 0: detection and fuzzing of InceptionV1 channels

## What this stage does

It runs step 0 of the DeepDreams evaluation plan. The plan scores explanations of one feature. Here a
feature is one channel of InceptionV1's `mixed4b` layer, and a VLM judge (Claude Sonnet 5.5, through
Claude Code) answers yes/no questions about test images. Each explanation is shown to the judge in one
of four ways.

| Explanation | What the judge sees |
|---|---|
| `random_fv` | The FV of another, random channel, introduced with the same words as a real FV. This is the baseline. |
| `fv` | The channel's FV. |
| `examples` | The 5 ImageNet images that activate the channel most. |
| `fv+examples` | Both. |

Each explanation runs in two tasks:

- **Detection:** the judge sees a test image and answers whether the feature activates on it.
- **Fuzzing:** the test image is always an activating one and carries a red contour. The judge answers
  whether the contour marks where the feature activates. Half of the contours are the feature's real
  region and half are a decoy, the region of another channel.

Both tasks are balanced, so chance is 50%.

The code has two parts. `feature_eval/` holds the method and imports nothing from this repo; it is
meant to be copied into the diffusion repo unchanged (see `TRANSFER.md`). The other three files adapt
the method to InceptionV1 and ImageNet.

## Shape letters

Shape comments in the code use these letters, for example `# (N, F)`.

| Letter | Meaning | Size here |
|---|---|---|
| `N` | examples, the dataset images | 50,000 (ImageNet validation) |
| `F` | features, the channels of one layer | 512 (`mixed4b`) |
| `h`, `w` | an activation map | 14 × 14 |
| `H`, `W` | an image | 224 × 224 |
| `B` | batch | 128 when scoring |

PIL gives an image size as `(W, H)`, and torch wants `(H, W)`. `regions.region` converts between them.

## How one feature set is built

`build_feature_set` in `feature_eval/feature_set.py` does this for one channel:

1. It reads the score of every image for this channel: the spatial max of its activation map.
2. It takes the 5 top-scoring images as the `examples` explanation. These 5 never appear as test images.
3. It picks one random other channel, whose FV becomes `random_fv`.
4. It splits the activating images (top 10% by score) into 10 deciles of equal size, weakest first, and
   shuffles each decile. It shuffles the non-activating images (at or below the median) as well.
5. **Detection** takes the first 10 images of each decile (label yes) and the first 100 non-activating
   images (label no). That makes 200 items.
6. **Fuzzing** walks through each decile again from its start, with 5 "true" slots and 5 "decoy" slots
   in random order. A true slot draws the channel's own region on the next image. A decoy slot needs the
   next image that also activates some other channel whose region overlaps the true one by at most
   0.3 IoU; images without such a channel are skipped. That makes 100 items.

Each item becomes one question per explanation kind, so a channel costs 300 × 4 = 1,200 judge calls.

## What is stored

| Path | Contents |
|---|---|
| `eval_cache/mixed4b_scores.npy` | `(N, F)`, float32. The spatial max of every channel on every image. Computed on the first run, by one pass over ImageNet validation. |
| `eval_cache/fv/mixed4b_<c>.png` | The FV of channel `c`, 128 × 128, 512 steps. Rendered the first time a feature set needs it. |
| `results/eval/mixed4b/<c>/meta.json` | The channel, its random channel, the 5 explanation examples and the `EvalConfig`. |
| `results/eval/mixed4b/<c>/items.jsonl` | One `Item` per line. 200 detection items, then 100 fuzzing items. |
| `results/eval/mixed4b/<c>/explanations/` | `fv.png`, `random_fv.png`, `example_0.png` … `example_4.png`. |
| `results/eval/mixed4b/<c>/detection/`, `fuzzing/` | The test images, `000.png` and up. Fuzzing images already carry the contour. |
| `results/eval/mixed4b/<c>/judgements/<judge>.jsonl` | One `Judgement` per line: item id, explanation kind, the raw answer, the parsed prediction and the label. |

Both folders are in `.gitignore`. An item line looks like this:

```json
{"id": "fuzzing/099", "task": "fuzzing", "example": 3002, "image": "fuzzing/099.png", "label": false, "decile": 9, "activation": 1803.3, "marked_feature": 441, "decoy_iou": 0.0}
```

## Read in this order

1. `feature_eval/subject.py`. The subject is the model under study: its dataset images, its features'
   activations on them and their visualizations. Its four methods are all a host provides, and
   everything else only calls them.
2. `feature_eval/sampling.py`. `ActivationBounds` decides what "activating" and "non-activating" mean.
   `decile_pools` and `inactive_pool` give the shuffled pools that items are drawn from.
3. `feature_eval/regions.py`. `region` is the half-max area, `draw_contour` draws it, and `pick_decoy`
   finds the decoy.
4. `feature_eval/feature_set.py`. Read the types first: `ExplanationKind`, the `SHOWN` table, `EvalConfig`,
   `Item` and `FeatureSet`. Then `build_feature_set`, `detection_items` and `fuzzing_items`. In
   `fuzzing_items`, the `candidates` iterator is shared by all slots of a decile, which is how a skipped
   image stays skipped.
5. `feature_eval/prompts.py`. The exact words the judge reads, and `parse_answer`.
6. `feature_eval/judge.py`. The `Judge` protocol is the seam for another VLM. `ClaudeCodeJudge` runs the
   local `claude` CLI on your subscription with no tools, no saved session and none of your settings.
7. `feature_eval/evaluate.py`. `judge_feature_sets` asks every unanswered question, up to 8 at a time,
   and appends each answer as it arrives. `scores` turns the judgements into accuracies.
8. `imagenet.py`, then `inception_subject.py`, then `evaluate_inception.py`. The InceptionV1 host.
9. `tests/conftest.py`, then the tests in the order above. `FakeSubject` in `conftest.py` is a whole host
   in 30 lines: single-peak maps and plain images whose colour encodes the example index. Read
   `tests/test_feature_set.py` closely. Its assertions are the rules of step 6 above.
10. `evaluation.ipynb`. It walks through every step on channel 137, then shows the results.
    `fuzzing.ipynb` shows all 100 fuzzing items of every channel.

## Run it

Run every command from the repository root.

```sh
.venv/bin/python -m pytest
uvx ruff check . && uvx ruff format --check .
.venv/bin/python evaluate_inception.py 137 260 324 432 452
.venv/bin/python evaluate_inception.py 137 --model claude-opus-5-5
```

`evaluate_inception.py` builds the items of a channel that has none, asks only unanswered questions and
prints the scores. A run that stops halfway continues where it stopped. `--rebuild` rebuilds the items
and deletes the channel's judgements with them. The judge needs `claude` logged in on this machine.

## Results (Mac, mps; judge Claude Sonnet 5.5)

5 channels, 6,000 judgements, no failed calls, no answer without a yes or no.

| Channel | Detection: random FV / FV / examples / FV + examples | Fuzzing: random FV / FV / examples / FV + examples |
|---|---|---|
| 137 | 0.55 / 0.60 / 0.69 / 0.73 | 0.55 / 0.61 / 0.56 / 0.57 |
| 260 | 0.48 / 0.77 / 0.75 / 0.75 | 0.54 / 0.64 / 0.56 / 0.59 |
| 324 | 0.59 / 0.61 / 0.59 / 0.62 | 0.44 / 0.56 / 0.56 / 0.59 |
| 432 | 0.36 / 0.62 / 0.78 / 0.78 | 0.40 / 0.35 / 0.26 / 0.32 |
| 452 | 0.47 / 0.56 / 0.69 / 0.68 | 0.52 / 0.64 / 0.65 / 0.58 |
| Mean | 0.49 / 0.63 / 0.70 / 0.71 | 0.49 / 0.56 / 0.52 / 0.53 |

Each cell rests on 200 (detection) or 100 (fuzzing) answers, so one cell is good to about ±7 to 10
points.

- **Detection.** The FV carries information (0.63 against 0.49 for a random FV). The examples do better
  (0.70), and adding the FV to them changes almost nothing.
- **Fuzzing** is near chance on average. Without channel 432 it is 0.61 for the FV, 0.58 for the
  examples and 0.51 for a random FV.
- **Weak deciles look non-activating.** Images of the four weakest activating deciles (the 90th to 94th
  percentile) are called non-activating about 75% of the time. The top decile reaches 0.66 with the FV
  and 0.88 with the examples. Non-activating images are answered correctly about 93% of the time with the
  examples.

### Channel 432 is below chance on fuzzing

The judge says yes to 5% of 432's true contours and to 43% of its decoys. The labels are right. 432's
strongest activation sits in the background just above the animal it responds to, because a `mixed4b`
position sees far beyond its own cell. The half-max region marks where the activation is, not what
caused it, so no explanation can pass. Only 5 of the 50 true regions lie mostly on the image border, so
this is not a border artifact.

## Checks beyond the tests

These came from throwaway scripts, not from code in the repository.

- For every channel: 200 detection and 100 fuzzing items, 10 per decile, none of the 5 explanation
  examples among them, every decoy IoU at most 0.30.
- `feature_eval/` copied into an empty folder and run with `python -I`, a fake sparse host and an oracle
  judge: 100% accuracy, and a second run asked nothing.
- An 8-call smoke test of the judge: all correct, and no session files written by the CLI.
- The InceptionV1 activations on mps and cpu differ by at most 0.005.
- Region size can be a shortcut. On channel 452 the true regions cover 17.4% of the image and the decoys
  7.0%.
- **This restyle changed no behavior.** Before and after it, a script rebuilt all 5 channels into a
  temporary folder. All 309 files per channel were byte-identical to the stored ones, and the scores
  table computed from the stored judgements was identical.
- Each of six deliberate bugs makes at least one test fail. The six bugs were: a contour without border
  padding, unshuffled deciles, an example reused within a decile, re-asking answered questions, parsing
  the first yes/no instead of the last, and a retry without waits.

## Dependencies added

`huggingface-hub` and `pyarrow` (ImageNet validation from the `ILSVRC/imagenet-1k` parquet files),
`anyio` (concurrent judge calls), `claude-agent-sdk` (the judge), `pytest`.

## Decisions you made

- Channels are the features, InceptionV1 is the model, and ImageNet validation from Hugging Face is the
  dataset.
- Activating means the top 10% of a channel's scores. Non-activating means at or below the median.
- Fuzzing uses activating images only. Its decoy is a random other channel of the same layer that the
  image also activates, with IoU at most 0.3.
- The judge is Claude Code on your subscription, as a proof of concept. It sees one test image per call
  and answers only yes or no.
- `feature_eval/` is one self-contained folder, so it moves to the diffusion repo unchanged.
- The full run used Sonnet on all 5 channels.

## Choices made without asking

- A channel's score on an image is the spatial max of its map, taken after the ReLU (`mixed4b`). The FV
  optimizes `mixed4b_pre_relu`. On an activating image the ReLU changes neither the max nor the half-max
  area.
- Images are resized so the short side is 224 px (bicubic), then center-cropped.
- The FV uses the recipe of `new.ipynb`: FFT parameterization, decorrelated colour, transformation
  robustness, Adam at lr 0.05, 512 steps, 128 px.
- The region is the area above half of the map's own max, after bilinear upsampling, with a red contour
  3 px wide.
- Detection and fuzzing draw from the same shuffled deciles, so they mostly share images. Fuzzing has
  30 candidates per decile for its 10 slots.
- The random FV is a single other channel, so the baseline varies per channel (0.36 on 432's detection).
- An answer is the last "yes" or "no" in the text. An answer with neither counts as wrong.
- Every random draw of a channel comes from one generator seeded with `[0, channel]`, in a fixed order:
  the random channel, the 10 decile shuffles, the non-activating shuffle, then for each decile its slot
  order and its decoy draws. Changing that order changes the items, and stored judgements then no longer
  match.
- A failed judge call is retried twice, after 10 s and then 20 s. If it still fails it is logged and
  left for the next run.
- Up to 8 judge calls run at a time.
- The restyle used the diffusion repo's ruff settings (line length 99, rules `E4`, `E7`, `E9`, `F`, `I`),
  not interpreting-rvq's line length of 120, because `feature_eval/` moves there.
- The restyle removed the re-exports from `feature_eval/__init__.py`, so every import names its module.
  It also renamed `tasks.py` to `feature_set.py` and replaced `pending` with `unanswered`.

## Known warts

- `inception_subject.py` sets `PYTORCH_ENABLE_MPS_FALLBACK` before it imports torch, because mps lacks
  `avg_pool3d`. Torch reads the variable only when it is first imported, so a notebook must import
  `inception_subject` before anything that imports torch.
- pytest prints one deprecation warning from anyio's pytest plugin. Nothing fails.
- `tf-testing.py` and `tmp.py` are staged but were never part of this work.
