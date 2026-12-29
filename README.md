# Music genre recognition (FMA-medium): CNN vs MERT vs AST

Predict the genre of a clip (up to 30 s) with top-3 probabilities. Three models are compared on the
official, artist-separated FMA-medium test split:

- **A. CNN from scratch** on 22.05 kHz log-mel spectrograms (4.98M parameters).
- **B. Audio Spectrogram Transformer (AST)**, fine-tuned from the AudioSet checkpoint (86M parameters).
  A reduced run (first 8 of 12 layers frozen) and a full fine-tune, both 3 epochs on a 6 GB laptop GPU.
- **C. Frozen MERT-v1-95M embeddings** + a learnable layer-weighted sum and a small MLP head.

## Results (official test split, 2,572 tracks, track level)

| Model | Runs | Top-1 acc | Macro-F1 |
|---|---|---|---|
| A. CNN (from scratch) | 4 seeds | 0.673 ± 0.002 | 0.465 ± 0.005 |
| C. MERT + head | 5 seeds | 0.683 ± 0.004 | 0.496 ± 0.004 |
| B. AST, 8 layers frozen, 3 epochs | 3 seeds | **0.705 ± 0.003** | **0.533 ± 0.004** |
| B. AST, full fine-tune, 3 epochs | 1 run | 0.702 | 0.531 |
| B. AST, 8 layers frozen, 10 epochs (early-stopped, best epoch 6) | 1 run | 0.682 | 0.510 |

Mean ± std over training seeds. Top-3 accuracy and weighted-F1 (seed 42 / single runs):
CNN 0.845 / 0.651, MERT 0.846 / 0.680, AST (8 frozen) 0.862 / 0.701, AST (full) 0.856 / 0.695.

Full per-genre table, confusion matrices and error analysis: [reports/results.md](reports/results.md).
Per-run files are in `outputs/<run>/` (`classification_report_test.txt`, `confusion_test.png`, `metrics.csv`).

Honest reading of the numbers:
- AST is best, then MERT, then the CNN. Paired bootstrap over the test tracks (macro-F1): MERT − CNN +0.031
  (95% CI 0.010 to 0.050), AST (8 frozen, 3 seeds pooled) − MERT +0.038 (0.012 to 0.064), AST − CNN +0.068
  (0.041 to 0.096).
- AST's seed spread (0.004) is as small as for the CNN and MERT, so its lead over MERT is real, not seed luck.
  The intervals cover test-set sampling only.
- Training longer did not help: the 10-epoch run peaked on validation at epoch 6 (0.559) and then overfit
  (train acc 0.86 vs val 0.71), so early stopping picked epoch 6. Its test macro-F1 (0.510) is 0.024 below the
  3-epoch recipe (95% CI −0.046 to −0.002) and not clearly better than MERT (+0.014, −0.007 to 0.036). This is a
  single run, so treat it as "no evidence that more epochs help", not as proof they hurt. The 3-epoch OneCycle
  schedule seems to suit this setup. Fine-tuning all layers also made no measurable difference to freezing 8
  (−0.003, 95% CI −0.017 to 0.012).
- Blues, Easy Listening and Soul-RnB are essentially not learned by the CNN and MERT (F1 0.00-0.18); AST reaches
  about 0.16 on Blues (three-seed mean), but Easy Listening stays at 0.00 for every model (6 test tracks).
  The explanations for the errors were tested ([reports/error_analysis_tests.md](reports/error_analysis_tests.md)):
  scarcity matters, but genres with plenty of data (Instrumental vs Folk) also overlap, and both models make the
  same mistakes; label ambiguity itself cannot be tested because FMA-medium keeps only single-genre tracks.
  Training counts are 58, 13 and 94 tracks against 5,677 for Rock. Alternative loss weights, class-balanced
  sampling and post-hoc prior correction did not improve validation macro-F1
  (details: [reports/imbalance_and_uncertainty.md](reports/imbalance_and_uncertainty.md)).
- Validation macro-F1 is optimistic for MERT (0.542 val vs 0.496 test) because configurations and epochs were
  picked on a noisy metric. Quote the test numbers.

## Reproduce

Requirements: Python 3.12, an NVIDIA GPU (developed on a 6 GB RTX 3060 laptop), ~100 GB free disk
(measured: 7.8 GB of mels, 34 GB of 24 kHz waveforms, 1 GB of MERT embeddings, and 62 GB of raw
zips plus unzipped audio, about 105 GB in total; delete the zips afterwards to save ~30 GB).
No ffmpeg is needed (libsndfile decodes MP3).

```bash
python -m venv .venv && .venv/Scripts/activate            # Windows; use bin/activate elsewhere
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu130   # match your driver
pip install -r requirements.txt

# data: download + verify SHA1 (see https://github.com/mdeff/fma), unzip into data/raw/
#   data/raw/fma_metadata/  data/raw/fma_small/  data/raw/fma_medium/

python src/prepare_metadata.py --subset small
python src/prepare_metadata.py --subset medium
python src/preprocess_mels.py --subset small              # one MP3 decode -> mel cache + 24 kHz waveform cache
python src/preprocess_mels.py --subset medium             # ~45 min; logs bad files to data/bad_tracks.txt

# pre-flight checks (also run automatically before each full run)
python src/train.py --config configs/cnn.yaml --smoke     # one batch forward/backward
python src/train.py --config configs/cnn.yaml --quick     # 3 epochs on fma_small

python src/train.py --config configs/cnn.yaml             # Model A, ~75 min
python src/extract_mert.py --config configs/mert.yaml     # ~30 min, resumable
python src/train.py --config configs/mert.yaml            # Model C, ~1 min
python src/evaluate.py outputs/cnn outputs/mert --umap    # writes reports/results.md (overwrites it!)
bash scripts/run_cnn_seeds.sh                             # CNN seeds 1-3 (~80-95 min each)

# Model B (AST): ~25 min/epoch with 8 layers frozen, ~40 min/epoch fully trainable (heat-throttled laptop GPU)
python src/train.py --config configs/ast.yaml              # reduced: freeze_layers 8, 3 epochs, all training data
python src/train.py --config configs/ast.yaml --set run_name=ast_full model.freeze_layers=0
python src/evaluate.py outputs/ast outputs/ast_full --split test --no-report
bash scripts/run_ast_seeds.sh                              # 2 extra seeds + 10-epoch run + final analysis (~5-7 h)

# extra analyses
python src/sweep.py && python src/analyze_sweep.py --stage select && python src/analyze_sweep.py --stage final
python src/error_analysis.py                              # tests of the error-analysis explanations

python app/demo.py                                        # Music Genre Classifier web demo (best evaluated model; opens in your browser)
# Windows without activating the venv: .\.venv\Scripts\python app\demo.py   (or double-click run_demo.bat)
```

`bash scripts/run_overnight.sh` chains everything after the data is unzipped. Every step is resumable.

### Checking the reported numbers without retraining

The repository includes the small result files of every run in `outputs/<run>/` (`summary.json`,
`eval_test.json`, `eval_validation.json`, `metrics.csv`, classification reports, confusion matrices and
`probs_test.npz` / `probs_validation.npz`, the per-track predicted probabilities), the training logs in `logs/`,
plus the small files the analysis needs from `data/` (`splits_medium.csv`, `genres_medium.json`,
`mel_stats_medium.json`, `bad_tracks.txt`, `track_tags.csv`). The model checkpoints (`best.pt`, about 330 MB for
each AST run) and the MERT embeddings are too large for git and are attached to the GitHub Release
`v1.0-checkpoints` (see below). The audio and the caches are not included; `DATA_REDOWNLOAD.md` explains how to
get them again. Seed means, paired bootstrap intervals and the imbalance-sweep tables can be recomputed from the
saved predictions alone:

```bash
python src/analyze_sweep.py --stage final     # -> reports/imbalance_and_uncertainty.md
```

`src/error_analysis.py` additionally needs the MERT embeddings (`data/embeddings_all.npy`, 1 GB, attached to the
Release) and the FMA metadata (see `DATA_REDOWNLOAD.md`).

### Running the demo without training

The GitHub Release `v1.0-checkpoints` has the trained checkpoints of every run as `<run>_best.pt`. For the demo
only the seed-42 AST model is needed: download `ast_best.pt` from the Release and save it as
`outputs/ast/best.pt`, then install `requirements.txt` and run `python app/demo.py`. The demo picks the run with
the best test macro-F1 that has a checkpoint and an `eval_test.json` (AST). On the first start it downloads the
pretrained AST model (`MIT/ast-finetuned-audioset-10-10-0.4593`) from Hugging Face, so it needs an internet
connection once. Without any checkpoint the demo stops with a message asking for a trained model.

### Final report figures

`final_report/make_figures.py` (data figures and `numbers.json`), `final_report/diagrams.py` (pipeline and
architecture diagrams) and `final_report/build.py` (HTML to PDF) rebuild the course report from the saved
results. They need the full `outputs/` and `data/` produced by the steps above (the UMAP figures also need the
trained checkpoints and the MERT embeddings, both available from the Release).

## Design notes

- **One decode pass.** Each MP3 is decoded once; the script writes a 22.05 kHz log-mel
  (`data/mels`, float16, 128x1292) and a 24 kHz waveform (`data/wav24k`, float16). MERT reads the waveform;
  `audio.resample_on_load` / `datasets.WaveDataset` turn it into any other rate (e.g. 16 kHz for AST).
- **Splits.** FMA's official `training/validation/test` split, filtered with `subset in {small, medium}`.
  (Comparing the subset column as a string with `<= 'medium'` would wrongly include `large`.)
  Mel normalization statistics come from the training split only.
- **Evaluation.** Track level: five 10 s windows (5 s hop) per clip, softmax probabilities averaged.
- **Imbalance.** Cross-entropy weights proportional to 1/sqrt(class frequency) (not a sampler), label smoothing 0.1.
  Macro-F1 is the selection metric (early stopping and best checkpoint).
- **CNN training.** AdamW, OneCycle, bf16, batch 32, 30 epochs, SpecAugment, +-6 dB gain, mixup 0.2.
  Reported train accuracy is measured against pre-mixup labels, so it understates real training accuracy.
- **MERT.** fp16, 5 s chunks, mean over time and chunks, 13 layers x 768. The code is pinned to
  `transformers<5` and a specific MERT code revision: under transformers 5.x the remote code returned no hidden states.

## AST (implemented)

`src/models/ast_model.py` registers `ast` in the model registry. It takes 16 kHz waveform crops
(`data.kind: wave`, resampled from the 24 kHz cache by `WaveDataset`) and computes the filterbank features
inside `forward()` on the GPU, verified identical to `transformers`' `ASTFeatureExtractor` (max abs diff 0.0).
Settings in `configs/ast.yaml`: `MIT/ast-finetuned-audioset-10-10-0.4593`, 10.24 s crops, 3 evaluation windows,
head lr 1e-3, backbone lr 1e-5, bf16, batch 8, non-reentrant gradient checkpointing (required so the trainable
layers get gradients when early layers are frozen), same class-weighted label-smoothed loss as the other models.
`scripts/time_ast.py` measures the step time and picks a time-budgeted setup; real epochs took about 1.65x the
cool-GPU estimate because of heat throttling. The demo serves it through a `wave` branch.

See [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) for the whole project in one page.

## Lessons learned

- A from-scratch CNN gets surprisingly close to frozen pretrained embeddings on FMA genres, and a fine-tuned
  AudioSet transformer is better again; label noise and class imbalance limit all three, more than model
  capacity does (rare genres stay near zero F1 for every model).
- Freezing 8 of AST's 12 layers made no measurable difference over 3 epochs and was ~1.6x faster.
- Three AST seeds agree (macro-F1 0.531-0.538); 10 epochs overfit and scored lower than 3.
- A short timing test on a cool GPU underestimated real epoch time by 1.65x on this laptop.
- Rare classes dominate macro-F1 and are the least reliable part of the evaluation.
- On Windows (spawn), idle persistent DataLoader workers each hold ~0.6 GB; on a 15 GB machine this
  slowed training until validation workers were capped at 2 and made non-persistent.
- 20 of 25,000 FMA-medium tracks are missing or corrupt; the pipeline logs and skips them.

## Layout

```
configs/  cnn.yaml mert.yaml ast.yaml                 src/  data, models, train, evaluate, extract_mert
app/demo.py  web demo (app/web/index.html)             reports/results.md  comparison + error analysis
scripts/run_overnight.sh  end-to-end chain             data/ outputs/ logs/  (gitignored)
```

Data: Free Music Archive (Defferrard et al., ISMIR 2017). Track licenses vary (Creative Commons);
do not redistribute the audio.
