# NewsLens Colab experiments

No notebooks have been executed on the laptop. The suite supplies code and data,
not trained checkpoints or research results. Select a **GPU runtime** in Colab.
Start each experiment in a fresh runtime. The notebooks preserve Colab's PyTorch
installation and install a fixed Transformers/PEFT stack; actual GPU execution
and package compatibility must be confirmed by the first Colab run.

## Quickest running report prototype: notebook 10

Run **10_report_prototype_FIRST.ipynb first** for a report model you can install
in the app without training or reviewing synthesis targets. Select a Colab GPU,
run the setup/upload cells, then the prototype and download cells. It exports
pretrained Flan-T5-base, generates a sample report, and checks that the exported
model reloads with identical output. It is a baseline demonstration, not a
fine-tuned model or a research result, and stays outside research comparison runs.

From the original project folder, install its downloaded ZIP:

```powershell
.venv\Scripts\python.exe scripts/install_llm_artifact.py "C:\path\to\synthesis_prototype_base.zip" --allow-baseline
```

Restart the backend and reopen an analyzed event. The report panel labels the
model as a pretrained baseline. For the first **fine-tuned** feature, run notebook
**02_rewriting_lora_r8.ipynb** and install its export normally; reanalyze the event
to populate sentence rewrites. Fine-tuned report synthesis still requires target
review in 00 before 06. Prototype output quality is not guaranteed.

## Files to upload

Open a notebook from this directory using Colab's **Upload notebook** option.
When prompted, upload `artifacts/colab/newslens_colab_data.zip` from this project.
The notebooks embed their shared Python modules, so no repository upload or
clone is needed. Google Drive keeps data, checkpoints and exports under
`MyDrive/NewsLens_LLM`. Do not upload `.env` or the whole project.

## Experiment matrix

| Notebook | Task | Adaptation | Seed |
|---|---|---|---|
| 01 | Sentence rewriting | Pretrained Flan-T5-base, no fine-tuning | 42 |
| 02 | Sentence rewriting | LoRA rank 8, alpha 16 | 42 |
| 03 | Sentence rewriting | LoRA rank 16, alpha 32 | 42 |
| 04 | Sentence rewriting | LoRA rank 8, alpha 16 | 43 |
| 05 | Multi-source synthesis | Pretrained Flan-T5-base, no fine-tuning | 42 |
| 06 | Multi-source synthesis | LoRA rank 8, alpha 16 | 42 |
| 07 | Multi-source synthesis | LoRA rank 16, alpha 32 | 42 |
| 08 | Multi-source synthesis | LoRA rank 8, alpha 16 | 43 |

Rank 8 vs 16 tests adapter capacity at a fixed alpha/r ratio. Seed 43 gives a
limited repeat of rank 8; this is not a comprehensive multi-seed study. Keep
learning rate, effective batch size, epochs, dropout, data, base revision and
generation settings fixed. Baselines have zero training updates. Each task has
its own context limits; compare configurations **within a task**, not across tasks.

Rewriting uses a 256-token input budget and 128-token output limit; synthesis
uses 1024/256. All use deterministic four-beam decoding. LoRA training uses q/v
targets, dropout 0.05, learning rate 2e-4, at most five epochs, batch 2 with eight
accumulation steps, FP32 and gradient checkpointing. Validation loss selects the
checkpoint with patience two. WNC overlong examples are excluded from loss
computation with counts recorded; generation evaluation retains every held-out
example and counts overlong inputs as failures. Synthesis validation targets
must fit the common output budget before experiments begin.

## Run order

1. After the optional notebook 10 prototype, run **01 and 02**. Rewriting data is already included. Compare base and
   rank 8 before spending time on 03/04. Do not change settings between runs
   inside the same suite. If memory forces a change, rerun all affected configs.
2. Run **00** to prepare synthesis targets. BASIL has no gold combined reports.
   This notebook optionally drafts reports with open Flan-T5-large. Existing
   cached teacher drafts remain marked as synthetic. Manually edit/review targets
   using the supplied evidence/source viewer, enter a reviewer name, and save.
   Complete the fixed training/validation targets before 05–08, and independently
   review test references before final testing. Drafts are never auto-approved.
3. Run **03/04** and **05–08** as budget permits. After the first generation run,
   `base_revision.json` freezes the exact base checkpoint. Task data signatures
   prevent changing reviewed targets between configurations. Keep those files
   in Drive. Changing data requires a new suite root and rerunning comparisons.
4. Run **09** to create validation metric tables, paired bootstrap comparisons
   and a blind human-review sheet. Hold the review key separately from reviewers.
5. Freeze all experiment choices, then opt into final testing in **09** by listing
   `FROZEN_RUNS`. This loads saved models and evaluates without retraining. Test
   predictions are retained and cannot be silently overwritten. Do not tune on
   the final test. You may predeclare all configs for a single final comparison.
6. Download each selected export ZIP using its notebook's final cell. Checkpoints
   stay in Drive for recovery; export ZIPs contain a self-contained merged model,
   its tokenizer/config, results and per-example predictions.

For a Colab interruption, set `RESUME_CHECKPOINT` to an existing checkpoint in
that run's Drive directory. Completed runs are protected from accidental reruns.
The second seed is another experiment, not a resume. Export reload is checked in
Colab before scoring. This does not substitute for checking generated facts.

## Data and interpretation

The packaged WNC splits have 29,811 train, 698 validation and 999 test pairs after
normalizing whitespace/case and removing empty/unchanged/repeated source or target
text. Held-out examples take precedence during deduplication. Original JSONL
lacks page/revision grouping, so exact deduplication does not establish page-level
isolation. WNC edits are reference edits; transfer to news requires separate review.

BASIL uses 70 train, 10 validation and 20 test events. Its 20 test events match the
existing classifier split. All three source articles remain in the same split.
The 10 existing report drafts are unreviewed. Remaining targets must be written
or generated and reviewed. A 100-event synthesis experiment is a pilot; more
notebooks do not create more independent data. Generated targets are synthetic
supervision, even after review; record that limitation in the research report.

Synthesis evidence is selected deterministically with equal per-source token
quotas and complete sentences. It is a lead-sentence baseline, not an automatic
fact verifier. Long articles may be only partially represented. The exact same
prompt code is embedded in Colab and used by the app. Reference claims must be
supported by the selected evidence, not merely by excluded article text.

Report ROUGE-1/2/L, correctly shaped corpus SacreBLEU, trainable parameters,
training/generation time, failures and peak GPU memory. Per-example predictions
include numeric preservation cues. These cues and similarity scores do not prove
neutrality or factual correctness. Human review should score factual support,
attribution, material coverage and editorial language, with critical errors
reported separately. Bootstrap intervals operate on BASIL events or WNC
sentences; they do not measure variation across training seeds.

## Install the selected artifacts

On the laptop, after downloading a trained export:

```powershell
.venv\Scripts\python.exe scripts/install_llm_artifact.py "C:\path\to\rewriting_lora_r8.zip"
.venv\Scripts\python.exe scripts/install_llm_artifact.py "C:\path\to\synthesis_lora_r8.zip"
```

The installer validates/extracts the merged deployment and updates only the
corresponding model path in `.env`. Existing destinations are preserved; use
`--destination models/<experiment-name>` when installing another configuration.
Baseline exports require explicit `--allow-baseline` so a baseline is not mistaken
for a fine-tuned checkpoint. Restart the backend after installation. Reanalyze
events to populate sentence rewrites; report generation reads original articles.

Application report serving never calls Gemini and never serves historical
Gemini report caches. New caches include article content, artifact identity and
prompt/config metadata. If no model is installed, the UI shows an unavailable
message. No factual quality claim can be made until the Colab outputs are reviewed.

Pinned training libraries: Transformers 4.57.3, PEFT 0.18.0, Accelerate 1.10.1
and Datasets 3.6.0. A GPU forward-pass smoke check verifies finite loss before
training starts. These pins are separate from the laptop's installed packages.

Implementation references: [Transformers Trainer](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/trainer),
[PEFT 0.18](https://huggingface.co/docs/peft/v0.18.0/en/index).
