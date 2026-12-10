# Moving `feature_eval` to the diffusion repo

A brief for the agent that moves the detection and fuzzing evaluation from this repo
(`feature-visualization`) to `/Users/max/Documents/Programming/phd/deep-dreams/diffusion-deep-dream-research`.
The diffusion repo is shared with a colleague (Adam Szokalski), so keep its style and avoid changes to code
the move does not need.

## Goal

Score explanations of diffusion-model features with the same detection and fuzzing method that already runs
on InceptionV1 here. A feature is a raw channel or an SAE latent of the hooked UNet layer. There are four
explanation kinds:

- **random FV:** the FV of another, random feature. This is the baseline.
- **FV:** the feature's own FV (deep dream).
- **examples:** the feature's top dataset examples.
- **FV + examples:** both together.

## What to move

| Here | In the diffusion repo |
|---|---|
| `feature_eval/` (8 files) | Copy it as it is. Change only what the move forces. |
| `tests/` (7 files) | Copy them into a subfolder of the diffusion repo's `tests/`. They need no model. |
| `inception_source.py` | Do not move it. It is the model for the new adapter. |
| `evaluate_inception.py` | Do not move it. It is the model for the new runner or Hydra stage. |
| `evaluation.ipynb` | Do not move it. It shows every step, and the diffusion version can mirror it. |
| `imagenet.py`, `fuzzing.ipynb` | Not needed. |

Read `docs/stages/00-detection-and-fuzzing.md` before you start. It explains the method, the stored
files, every choice made so far and the order in which to read the code. `feature_eval/__init__.py` is
empty, so every import names its module, for example `from feature_eval.feature_set import
build_feature_set`.

The package imports only numpy, torch, Pillow and anyio, plus `claude-agent-sdk` (imported lazily inside
`ClaudeCodeJudge`). It never imports from the host. Keep it that way.

## The host contract (`FeatureSource`)

A host builds one source per (layer, timestep). Within one source, examples are indexed
`0..n_examples-1` and features are indexed `0..n_features-1`.

- **`scores() -> np.ndarray (n_examples, n_features)`:** one score per example and feature. InceptionV1 uses
  the spatial max. This score ranks the examples, sets the deciles, and gives the top-5 explanation
  examples.
- **`images(indices) -> list[PIL.Image]`:** RGB, in the order of `indices`. These images are what the
  judge sees.
- **`activation_maps(index) -> torch.Tensor (n_features, h, w)`:** the maps of all features on one example.
  Only fuzzing uses them. Decoys need the maps of other features too.
- **`visualization(feature) -> PIL.Image`:** the FV.

`ActivationBounds` sets what "activating" and "non-activating" mean:

- `from_quantiles(scores)`: activating means the top 10%; non-activating means at or below the median.
  Use it for dense features.
- `sparse(n)`: activating means > 0; non-activating means == 0. Use it only for features that really are
  sparse.

## Decisions the user already made (do not reopen them)

- One yes/no question per judge call, with one test image per call. The answer is parsed as the last
  "yes" or "no" in the text, and an unparsed answer counts as wrong.
- Detection uses 10 activating items per decile of the activating set (100 in total), plus 100
  non-activating items.
- Fuzzing uses activating examples only: 10 per decile, of which 5 carry the feature's true region and 5
  carry a decoy region.
- The region is the area above half of the map's own max, after bilinear upsampling to the image size. It
  is drawn as a red contour, 3 px wide.
- A decoy is the region of a random other feature of the same layer that this image also activates, with
  IoU ≤ 0.3 against the true region.
- The judge is Claude Code, running on the user's subscription through the Agent SDK. This is a proof of
  concept; it may later become an open-weights model or stay Claude Code.
- The `Judge` protocol is the seam for swapping the judge. `ClaudeCodeJudge` runs with no tools, no saved
  session, `setting_sources=[]`, and `max_turns=1`.
- Judgements are appended to `judgements/<judge name>.jsonl`, and a rerun skips questions that already
  have answers.
- Each feature costs 300 items × 4 kinds = 1,200 calls. The InceptionV1 run of 5 channels made 6,000
  Sonnet calls, with no failures and no unparsed answers.

## What InceptionV1 showed (the diffusion version should be able to show the same)

Mean accuracy over `mixed4b` channels 137, 260, 324, 432 and 452:

| | random FV | FV | examples | FV + examples |
|---|---|---|---|---|
| detection | 0.49 | 0.63 | 0.70 | 0.71 |
| fuzzing | 0.49 | 0.56 | 0.52 | 0.53 |

- **Fuzzing fails on some features.** Channel 432 scores below chance because its activation peaks in the
  background next to its object (receptive-field offset). A half-max region marks where the activation is,
  not what caused it. The user has not yet decided whether to use attribution-based regions. Expect the
  same failure on diffusion features.
- **Weak deciles look non-activating.** The judge calls most items in the weakest activating deciles
  non-activating, so always report accuracy per decile.
- **The random-FV baseline varies per feature,** because it is a single other feature; it was 0.36 on
  channel 432's detection.
- **Region size can be a shortcut.** On channel 452, true regions covered 17% of the image and decoys 7%.
  Check this for every new feature set.

## Facts about the diffusion repo

These were checked on its `main` at `9518290`.

**Code style**

- Python 3.12, installed with flit (`pip install -e .`) in a conda environment.
- ruff, line length 99, with lint rules `E4,E7,E9,F,I` and isort `force-sort-within-sections`.
  `feature_eval/` already passes this config.
- `ty` type-checks both `diffusion_deep_dream_research` and `tests`.
- Tests run with pytest (`make test`) and live in `tests/`, which includes `tests/mocks/mock_sae.py`.

**Pipeline**

- Hydra stages `s00_provision` … `s06_representation` live in `diffusion_deep_dream_research/stages/`.
  Each stage is registered in `main.py` and in `config/config_schema.py`, with its config in
  `conf/stages/*.yaml`.
- Stages run on PLGrid (`infrastructure=athena`, SLURM, A100) or locally.
- A later stage finds an earlier stage's output through a `*_results_dir` path under `outputs_dir`.

**Model**

- The default setup is the `style50` model, `target_layer_name: up_blocks.1.attentions.1`, and
  `use_sae: true` with SAeUron.
- "Encoded" activations are `sae.pre_acts(x)`. These are pre-activation values, so they may not be sparse.
  Check them before you choose `ActivationBounds.sparse`.

**Capture (`s01_capture.py`, `core/hooks/capture_hook.py`)**

- For each batch and each captured timestep, capture saves `capture_raw.safetensors` and
  `capture_encoded.safetensors` with shape `(batch, channels)`, plus the final generated images and
  `prompts.json`.
- The **mean** over spatial positions is saved, not the max. No spatial maps are kept.
- No seeds are set, so a generated image cannot be regenerated.

**Dataset examples (`s02_timestep_analysis.py`)**

`dataset_examples*.json` maps channel → timestep → a list of (prompt, image path). An image is listed
under a channel when that channel is among the image's top-k channels. This differs from this package's
`top_examples`, which takes the images with the highest score for one feature.

**Deep dreams (`s05_deep_dream.py`, `utils/deep_dream_results_reading_utils.py`)**

There are deep dreams per channel and timestep, in a `noise` mode and a `no_noise` mode, with several
`variant_idx` each.

**Dependencies**

`pyproject.toml` lists neither `anyio` nor `claude-agent-sdk`.

## Open decisions for the user (ask; do not pick defaults)

1. **Score definition.** Capture stores spatial means, while InceptionV1 ranks by spatial max. Should the
   scores be means (no recapture needed), or should capture also store the max?
2. **Spatial maps for fuzzing.** None are stored, and images cannot be regenerated without seeds. The
   options are:
   - store maps during capture, which is large: n_images × n_features × h × w per timestep;
   - store the seeds and regenerate the roughly 150 images each feature needs;
   - run detection only for now.
3. **Timestep.** Which timestep, or timesteps, does each feature use? The activity peaks from `s02` are the
   obvious candidates, and there is one `FeatureSource` per timestep.
4. **Which deep dream is "the FV".** The options are the `noise` or `no_noise` mode, and which variant.
   Several variants would need a change to `explanation_parts` and to the stored explanation folder.
5. **Which images are "the examples".** The options are the package's top-5 by score, or the existing
   `dataset_examples` lists.
6. **Region alignment.** The map comes from the noisy latent at timestep t, but the contour is drawn on the
   final image. At early timesteps the layout may still move. The map resolution is also coarse: about
   16×16 for `up_blocks.1` on a 512 px image; check this.
7. **Negative activations.** Raw attention outputs can be negative, and the half-max region assumes a
   positive max. Decide how to handle a map whose max is ≤ 0.
8. **Placement.** The options are `diffusion_deep_dream_research/evaluation/` (or similar) and whether it
   becomes a new Hydra stage such as `s07_evaluation`. Confirm with the user, because the colleague owns
   the structure.
9. **Where the judge runs.** `ClaudeCodeJudge` needs a logged-in `claude` CLI, so it most likely runs on
   the user's laptop, not on SLURM nodes. Consider building the items on the cluster, copying the folders,
   and judging locally.

## Steps

1. Copy `feature_eval/` into the chosen place. Fix only imports, if any. Run `ruff check` and
   `ruff format --check` with the repo's config. Run `ty`.
2. Add `anyio` and `claude-agent-sdk` to `pyproject.toml`. Ask whether the SDK should be an optional extra.
3. Copy the tests and run them. `tests/conftest.py` holds `FakeSource`, a host with no model, and
   `tests/test_evaluate.py` holds an oracle judge. Together they run the whole package. Move
   `conftest.py`'s fixtures to wherever the diffusion repo's pytest finds them.
4. Write the adapter `FeatureSource`, once the decisions above are settled, and test it on a few features
   with `build_feature_set` before judging anything.
5. Smoke-test the judge on about 8 calls, then run the full set. Watch for the region-size shortcut and for
   accuracy per decile.

## Pitfalls

- `inception_source.py` sets `PYTORCH_ENABLE_MPS_FALLBACK` before torch is imported. The reason is
  specific to InceptionV1 on a Mac, so do not copy it.
- `build_feature_set` deletes and rewrites the feature's folder, judgements included. Never point it at a
  folder that holds judgements you want to keep.
- Seeds are `default_rng([config.seed, feature])`, so items are reproducible per feature. The item set
  changes if the scores, the bounds or the config change, and old judgements then no longer match.
- The judge model's name is part of the judgements filename (`claude-code_<model>.jsonl`), so judges never
  overwrite each other.
