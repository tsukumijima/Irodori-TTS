# AGENTS.md

このリポジトリは [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) のフォークです。
AI コーディングエージェント向けに、ブランチ運用とコントリビューションのルールを以下に定めます。

## ブランチ戦略

### `main` ブランチ — upstream 追従用

- upstream 本家 (`Aratako/Irodori-TTS`) へプルリクエストを送る際の基底ブランチ
- upstream の更新があれば日常的に pull (fast-forward or merge) して追従する
- 基本的にはプレーンな upstream のコードがそのまま含まれる状態を維持する
  - PR が本家に取り込まれれば、マージコミットを除きコード差分はほぼゼロになる想定
  - このリポジトリ固有の CI 設定 (GitHub Actions) など、upstream に存在しない管理系ファイルが含まれることはあり得る

### `master` ブランチ — 独自フォークのメインブランチ

- このリポジトリのデフォルトブランチであり、独自に保守・発展させていくブランチ
- upstream に取り込んでもらう予定のない変更は、基本的にこちらに直接コミットしていく
  - 汎用性が低く自分用途に特化した機能追加
  - 一定の副作用やスタイルの好みがあり upstream へ提案するほどではない改善
  - その他、独自に積極的に改良していきたい変更全般
- pyproject.toml は自環境向けに大幅にカスタムされており、upstream の構成とは大きく異なる
  - 依存関係の管理は uv に統一しており、requirements.txt は存在しない
  - master ブランチに変更を加えた後は、必ず `uv run task lint` / `uv run task format` / `uv run task test` を実行し、コード品質をチェックすること

## upstream の対応環境を維持する契約

- ローカルで実機検証できない XPU や MPS などの実装も、upstream が対応している限りそのまま維持する
- `pyproject.toml` と `uv.lock` は手元の実行環境に必要な依存関係だけを解決してよく、任意バックエンドの依存関係を省いていることを、そのバックエンドの実装を削除する根拠にしない
- upstream のマージ後はデバイス選択、精度選択、同期、キャッシュ解放、量子化の分岐を比較し、フォーク側の機能追加と無関係に欠落した対応環境を復元する
- 実機を持たないバックエンドについては動作確認済みと表現せず、ハードウェアに依存しない契約試験と upstream の実装保持を検収範囲とする

## upstream マージ後のデッドコード確認

- upstream が削除した定義をフォーク側に残す場合は、現行コードからの利用箇所か、このリポジトリで明示した公開 API 契約を必要条件とする
- マージ後は upstream で削除されたクラス、関数、定数を抽出し、利用箇所のない残存物を新しい upstream の構造に合わせて削除する
- フォーク固有の低レベル API と学習・推論機能は、upstream に存在しないことだけを理由にデッドコードと判定しない

## README の同期契約

- `README.md` はフォーク固有のヘッダーを除き、常に upstream の `README.md` と同一に保つ
- フォーク固有の依存関係、機能、運用手順を `README.md` の本文へ反映しない
- upstream のマージ後は `git diff upstream/main -- README.md` を実行し、許可されたヘッダー以外の差分がないことを確認する
- フォーク固有のパラメーターや使い方は `docs/parameters.md` へ記録し、設計・運用契約は `AGENTS.md` へ記録する
- `docs/parameters.md` の先頭には、現行 `master` のフォーク固有パラメーターを含む文書であることを明記する
- upstream のマージ後は `docs/parameters.md` も確認し、現行の CLI・設定フィールド・フォーク固有機能が全て説明されている状態を保つ

## 第三者コードの移植契約

- 第三者リポジトリからコードを移植する場合は、出典 URL・対象リビジョン・著作権表示・許諾文を移植ファイルの先頭へ記載する
- 移植元のコード、コメント、Docstring は原文と英語表記を可能な限り保ち、Irodori-TTS の実行契約に必要な最小限の変更だけを加える
- リポジトリの通常のコメント文体と Docstring 規約は新規実装に適用し、原文保持が必要な第三者コードには機械的に適用しない
- 依存削減や入力形状の限定などで原文を変更した箇所は、何を保った移植かが分かる英語コメントを近傍に残す

## 推論ライブラリの責務

- Irodori-TTS は、モデル内部の状態や処理を安全に操作するための再利用可能な低レベル API を提供する
- 外部の推論パイプラインが必要とする操作を private メソッドや内部変数への直接アクセスで実現させず、内部の不変条件を保てる公開 API として切り出す
- HTTP、長文チャンク、要求単位の再試行、キャッシュの寿命管理など、呼び出し側の運用に属する状態を `SamplingRequest` や `InferenceRuntime` へ持ち込まない
- 高レベルの便利 API を追加する場合も、低レベル API と実装を共有し、同じモデル処理を複数の推論パイプラインで再実装させない
- コード、コメント、コミット、文書には、Irodori-TTS 単体で説明できない外部システムの名称、構成、運用、固有要件を記載しない

## 長時間学習の再開契約

- Speaker Inversion の学習レシピは対象 checkpoint 系列ごとに分け、既存レシピのモデル構成を別系列へ合わせて上書きしない
- Speaker Inversion の定期保存では、推論用の軽量な `.speaker.safetensors` と、optimizer・scheduler・step・乱数・dataloader の状態を含む学習再開用 sidecar を同時に保存する
- `--resume` は学習再開用 sidecar から frozen base model と話者埋め込みを復元し、中断前と同じデータ順・乱数状態で残りの step を継続できる状態を維持する
- warm-start 用の `--speaker-inversion-init-embedding` は新しい最適化として扱い、完全再開の代替として案内しない
- 話者トークンの学習は upstream と同じ乱数初期化の自由トークンだけを提供する。参照由来の固定基準に制約付きの残差を学習する方式は、乱数初期化の 16 トークンより劣ると確認して撤去済みであり、再導入しない。参照由来のゼロショット埋め込みからの warm-start も同様に劣ったため、推奨手順として案内しない

## v4.1 互換の契約

- v5 のコードベースを土台に、v4.1 のモデル (公開された v4.1-Small と同じ構成) の推論・学習・チェックポイント変換を同じコードで扱う。v4.1 専用の別コードベースは持たない
- v4.1 の構成は `irodori_tts.config.V41ModelConfig` で表し、v4.1 の学習コードが保存していた `model_config` のキーをそのまま厳密に読み込む。v5 と v4.1 はモデル構成のキー集合で見分ける (`is_v41_model_config_keys`)
- v5 の `ModelConfig` には v4.1 用のフィールドを追加せず、v5 のチェックポイントとエクスポートの形式を upstream と同一に保つ。v4.1 のエクスポートは v4.1 の学習コードと同じ形式 (`max_text_len`・`max_caption_len`・`ref_max_seconds`) で書く
- v4.1 のモデルは v4.1 の重みと同じパラメーター名と登録順を持つ (`wk_caption` / `wv_caption` を持ち、`prefix_encoder`・`style_encoder`・`pretrained_caption_backbone`・`wk_latent` を持たない)。v4.1 の単一キャプションは `Conditions` の `voice` の枠で受け渡し、`CONDITION_NAMES` は変えない
- v4.1 の数値の挙動は v4.1 の学習時の形を保つ。参照音声は完全なパッチだけを有効とし、Duration Predictor は `token_sum_dual_adarn_zero_no_aux`、キャプションは接頭辞なし、本文は v4.1 の正規化規則 (`normalize_v41_text`)、キャプションの CFG は本文・話者と同じ区間を使う。v5 の挙動はこれらの分岐の影響を受けない
- v4.1 の学習レシピ (`configs/train_v4_small*.yaml`) は `model` 節に v4.1 の構成をそのまま持ち、`train` 節と `sampling` 節は現行の設定名で書く。v4.1 の manifest は1行に `caption` (文字列か文字列の配列) を1つ持つ
- v4.1 で扱わないものは、MeanFlow 蒸留・継続生成・注釈タグ・v5 の重みからの初期化である (v4.1 の重みから v5 のモデルを初期化する upstream の経路は残す)。v3 以前の構成は扱わない
- v4.1 の互換に関わる変更では、`tests/test_v41_compat.py` と、v5 の挙動を固定する upstream のテスト (`tests/test_model.py` など) を両方実行する

## upstream のコード構成と不変条件

以下は upstream の `AGENTS.md` のうち、コード構成と不変条件に関する部分である。フォークの契約 (上記) と食い違う記述は、フォークの方針に合わせて書き換えてある。

### Map of the code

Entry points (repository root). `train.py` and `infer.py` are thin scripts over
`irodori_tts/`; the other four hold their own logic (the user interface, manifest building,
the LoRA merge, the quantization command line).

| File | Purpose |
| --- | --- |
| `train.py` | Training; calls the modules of `irodori_tts/training/` in order |
| `infer.py` | Command-line inference; options are generated from dataclass fields |
| `gradio_app.py` | Web UI over the same runtime |
| `prepare_manifest.py` | Dataset to latents and JSONL manifest |
| `convert_checkpoint_to_safetensors.py` | Export a `.pt` checkpoint or merge a LoRA adapter |
| `quantize_checkpoint.py` | Quantize an exported checkpoint |

Where to make which kind of change:

| Change | Files |
| --- | --- |
| Model architecture | `irodori_tts/model.py`, `encoders.py`, `layers.py`, `duration_predictor.py`, `duration_units.py` |
| Config fields and validation | `irodori_tts/config.py`, `irodori_tts/training/config_checks.py` |
| Sampling and guidance | `irodori_tts/rf.py`, `meanflow.py`, `guidance.py`, `generation.py` |
| Inference requests and runtime | `irodori_tts/request.py`, `inference_runtime.py`, `reference.py` |
| Checkpoint formats, loading, export | `irodori_tts/checkpoint.py`, `initialization.py`, `convert_checkpoint_to_safetensors.py` |
| Data, tokenization, text | `irodori_tts/dataset.py`, `tokenizer.py`, `text_normalization.py`, `prepare_manifest.py` |
| Training options | `irodori_tts/training/cli.py` |
| Which base checkpoint a run may start from | `irodori_tts/training/checkpoint_init.py` |
| Train/validation split, samplers, resume position in the data | `irodori_tts/training/data.py` |
| Speaker source and condition dropout per training row | `irodori_tts/training/condition_dropout.py` |
| Training checkpoint files, their names and retention | `irodori_tts/training/checkpoints.py` |
| Training loop, losses, logging | `irodori_tts/training/loop.py`, `step.py`, `losses.py`, `reporting.py` |
| What a mode trains; model and optimizer setup | `irodori_tts/training/freezing.py`, `model_setup.py`, `irodori_tts/optim.py` |
| LoRA, Speaker Inversion, quantization | `irodori_tts/lora.py`, `speaker_inversion.py`, `quantization.py` |

`irodori_tts/training/__init__.py` lists the training modules in the order a run goes
through them. `docs/architecture.md` has a module map of the whole package.

Tests live in `tests/`, one file per area (`test_model.py`, `test_training_config.py`,
`test_lora.py`, ...). `tests/support.py` builds tiny models, tokenizers and checkpoints; use
it instead of real weights. `tests/test_end_to_end.py` is the one slow test: it runs the
command-line scripts as subprocesses on a tiny model. The v4.1 compatibility is covered by
`tests/test_v41_compat.py`.

### Invariants

Breaking one of these breaks released checkpoints or users' configs. Do not change them as
a side effect of another change.

1. **Parameter names and registration order.** Released checkpoints are loaded by tensor
   name, and optimizer state in training checkpoints is positional, following
   `named_parameters()` order. Do not rename, reorder, add or remove parameters or
   persistent buffers of `TextToLatentRFDiT` and its submodules. Some names are historical
   (`caption_encoder` is the Voice projector, `wk_latent` projects the preceding audio); keep
   them. `tests/test_model.py` (`test_registration_order_and_copied_initial_values`) pins
   the order.
2. **Strict configuration.** Config files and the configs stored in checkpoints are
   validated against the dataclasses: an unknown key or a wrongly typed value is an error.
   Never add silent fallbacks or aliases for old keys.
3. **No truncation of inputs.** Text and captions over their token limits, and training
   clips over `sampling.max_clip_frames`, are errors. Inference bounds the generated
   duration and may crop the preceding audio of a continuation to fit the sampling window.
4. **v5 and v4.1.** v5 checkpoints load as v5 models and v4.1 checkpoints as v4.1 models
   (see 「v4.1 互換の契約」 above); nothing older loads. The reader of the published v4.1
   weights in `irodori_tts/initialization.py` also starts RF training of a v5 model from
   them.
5. **Public inference API.** The names in `__all__` of `irodori_tts.inference_runtime`
   (`InferenceRuntime` with `from_key` / `synthesize` / `synthesize_batch`, `RuntimeKey`,
   `SamplingRequest`, `SamplingResult`, `batch_compatibility_key`, `get_cached_runtime`,
   `clear_cached_runtime`, `default_runtime_device`, `list_available_runtime_devices`,
   `list_available_runtime_precisions`, `download_hf_checkpoint`, `save_wav`, and in this
   fork `InputLimitExceededError`, `SpeakerCondition`, `SpeakerInversionBaseCondition`)
   are used by external callers. Keep them importable from that module with the same
   roles.
6. **Random draws in training.** Seeded runs depend on the order and number of random
   draws; the docstrings in `irodori_tts/training/step.py` and `condition_dropout.py`
   state the order. Changing it changes every seeded run.
7. **Example configs are recipes.** `configs/*.yaml` must start a run of their mode with the
   current code and must not contain machine-specific or account-specific values;
   `tests/test_configs.py` checks both.

### Conventions

- Comments and docstrings are in English and explain *why* (a constraint, a unit, a
  non-obvious consequence), not what the next line does. Do not describe the history of the
  code in comments.
- No compatibility shims: no version switches, no aliases or re-exports for old names, no
  options kept "just in case". If something is replaced, the old form is removed. The v4.1
  compatibility of this fork is the one deliberate exception: its branches are keyed on
  `V41ModelConfig` (`model.is_v41`) and kept to the places where v4.1 behaves differently.
- Fail loudly: validate early and raise an error that names the offending key or file,
  rather than falling back to a default.
- Units are part of names: `*_frames` are latent frames, `*_seconds` seconds, `*_len` token
  counts. Flow time `t` is 1 at noise and 0 at data.
- Tests are organized by area. Add a test to the file of the area you change; add a new
  `tests/test_<area>.py` only for a new area. Use the fixtures of `tests/support.py`; this
  fork runs the tests with `pytest` (`uv run task test`).
- `uv run task lint` (Ruff and Pyright) and `uv run task format` must pass.
- Keep the docs in step with the code: a new or changed setting belongs in
  `docs/parameters.md`, a changed behavior in the guide that describes it.

### Common tasks

**Add a training config field.** Add it to `TrainConfig` (or `ModelConfig` /
`SamplingConfig`) in `irodori_tts/config.py` with its default and a comment if the meaning
is not obvious; validate it in `irodori_tts/training/config_checks.py`; document it in
`docs/parameters.md`; add it to the example configs only if a recipe needs a non-default
value. Two places do not pick a new `TrainConfig` field up by themselves: add it to
`INFERENCE_CONFIG_KEYS` in `irodori_tts/checkpoint.py` if inference must read it from an
exported checkpoint (an export stores only those keys of the train config), and to
`MEANFLOW_RESUME_OBJECTIVE_FIELDS` in `irodori_tts/training/config_checks.py` if it changes
the MeanFlow distillation target.

A new `ModelConfig` field is *not* rejected for existing checkpoints: a key that a
checkpoint does not store takes the dataclass default (only unknown keys are errors). The
default must therefore reproduce the behavior of every released checkpoint exactly. Also
add the field to `_V5_ONLY` in `irodori_tts/initialization.py` (unless v4.1 configs have
it), or the published v4.1 weights are not recognized any more. Removing or renaming a
field makes every existing checkpoint fail to load (unknown key). `V41ModelConfig` is the
format the v4.1 code saved; do not add, remove or rename its fields.

**Add a `train.py` option.** Add one `add_argument` in `build_parser`
(`irodori_tts/training/cli.py`) whose `dest` is the `TrainConfig` field name and whose
default is `None`, so that an omitted option leaves the config value alone.
`tests/test_training_config.py` (`test_options_have_no_default_of_their_own`,
`test_every_option_sets_its_train_config_field`) checks the mapping.

**Add an `infer.py` option.** Add the field to `SamplingRequest` (`irodori_tts/request.py`)
or `RuntimeKey` (`irodori_tts/inference_runtime.py`), then one `_add(...)` or
`_add_flag(...)` call in `infer.py`; the option takes its name and default from the field.
`tests/test_inference_cli.py`
(`test_every_option_sets_one_field_and_every_field_has_an_option`) fails if a field has no
option or an option sets no field. Add a control to `gradio_app.py` if it should be in the
UI, and decide whether the field belongs in `batch_compatibility_key`.

**Add a LoRA preset.** Add a regular expression over full module names to
`LORA_TARGET_PRESETS` in `irodori_tts/lora.py`. `tests/test_lora.py`
(`LoraPresetTests`) pins the set of modules every preset matches and fails for a preset
without a pinned set; add the expected set there. The same pattern applies to quantization
profiles (`irodori_tts/quantization.py`, `tests/test_quantization.py`).

**Change the model without breaking checkpoints.** Changes that keep every parameter and
persistent buffer (name, shape, order) are safe: restructuring `forward`, moving code between
functions, non-persistent buffers. Anything that adds, removes, renames, reshapes or
reorders parameters is a new checkpoint format: existing weights stop loading and optimizer
state stops matching. If that is intended, it needs an explicit migration path through
`irodori_tts/initialization.py` and updated example configs and docs. Run
`tests.test_model`, `tests.test_checkpoint`, `tests.test_initialization` and
`tests.test_end_to_end` after any change to the model.

**Change request handling at inference.** Validation lives in `irodori_tts/request.py`
(pure functions that turn request fields into a `RequestPlan`); loading and generation in
`inference_runtime.py` and `generation.py`. `tests/test_inference_runtime.py` and
`tests/test_generation.py` cover them with a tiny model and a dummy codec.

## upstream への貢献フロー

### 最初から upstream 貢献を意図する場合

1. `main` ブランチの最新から `feature/(適切な名前)` ブランチを切る
2. feature ブランチ上で PR 用の変更を重ねる
3. PR がマージされるかに関わらず、一旦 `master` ブランチにもマージして実利用する
4. upstream の PR がマージされたら `main` を pull して追従する

### master で実装した変更を後から upstream に投げる場合

`master` ブランチで実装・検証した変更を後から upstream へ提案したくなるケースもあり得る。
この場合は以下のいずれかの方法で PR 用ブランチを作成する。

- **cherry-pick が綺麗に適用できる場合:** `main` の最新コミットをベースに、当該変更のコミットを cherry-pick したブランチを生やす
- **cherry-pick では困難な場合 (変更が複数コミットに散らばっている等):** `master` ブランチでの変更のうち、当該機能・修正に関する差分だけを抽出し、`main` から `feature/(適切な名前)` ブランチを切って手動で適用する

## コミットメッセージ規約

コミットメッセージは以下のフォーマットに従う。

- upstream を取り込むマージコミットは Git が生成したメッセージをそのまま使い、通常コミット向けの Prefix や説明本文へ書き換えない
- rebase でマージを含む履歴を書き換えた場合は、完了後に各マージコミットの親とメッセージを旧履歴と照合する
- 通常コミットは単独で説明できる機能・修正単位へ分け、複数の独立した変更を1つの件名へ列挙しない

- 言語: **英語**
- Prefix: コミット内容に応じて以下のいずれかを付与する
  - `Add:` — 新機能の追加
  - `Update:` — 既存機能の改善・更新
  - `Fix:` — バグ修正
  - `Refactor:` — リファクタリング (機能変更なし)
  - `Remove:` — コード・ファイルの削除

### 例

```
Add: Speaker inversion training and inference pipeline
Update: Improve audio quality of watermark embedding
Fix: Incorrect tensor shape in duration predictor
Refactor: Extract shared utility functions from model.py
Remove: Deprecated legacy vocoder support
```
