# CLAUDE.md

Guidance for Claude Code sessions in this repository. It collects what earlier sessions (Nov 29 to Dec 4, 2026) established, so later sessions don't have to rediscover it.

## Project in one paragraph

CSE400 project: a summarization model **trained from scratch** (no pretrained language model) on **financial news**. It produces a short daily digest for everyday investors with little financial literacy. It began in 2023 (Seq2Seq + Bahdanau attention, poor output, no paper written) and was revived in Nov 2026 to aim for a paper. Every design choice should serve the end product, **one short digest entry per article** (headline + key sentence). Don't propose side tasks that don't feed that output. Full background: [PROJECT_PREMISE.md](PROJECT_PREMISE.md). Change log and results: [MODEL_IMPROVEMENTS.md](MODEL_IMPROVEMENTS.md).

## Files

| File | What it is |
|---|---|
| `Seq2Seq_Bahdanau_English.ipynb` | **Main notebook.** English summarization: unidirectional, unidirectional + beam search, and bidirectional Seq2Seq with Bahdanau attention. (It was called `Seq2Seq_Bahdanau_English_PC.ipynb` until Dec 4, 2026; that name is gone.) |
| `Seq2Seq_Bahdanau_Bangla.ipynb` | Bangla summarization (2023, not yet updated) |
| `b2e_translation.ipynb`, `translation_seq2seq.ipynb` | Bangla↔English translation (2023, not yet updated) |
| `clean_dataset.py` | Rebuilds `summarization_english_cleaned.csv` from the raw scrape. Verified to reproduce the file exactly. |
| `PROJECT_PREMISE.md` | Problem, research gap, dataset history, open questions |
| `MODEL_IMPROVEMENTS.md` | What was wrong with the 2023 model, every change made, results, next steps |

Data lives outside the repo: `E:\CSE400\summarization_english.csv` (raw) and `E:\CSE400\summarization_english_cleaned.csv` (cleaned: 42,571 rows, `site` column and a fixed `split` column of 34,049 / 4,263 / 4,259). The original scraper is **not** available.

## Where code runs

- **Training and evaluation run in Google Colab (L4 GPU)**, not locally. Files are on Drive under `/content/drive/MyDrive/CSE400 Dataset` (`SAVE_DIR`): the cleaned CSV, `glove.6B.300d.txt`, and `checkpoints/`.
- The local machine (Windows 11, Python 3.13, RTX 3050, torch 2.6.0+cu124) is for editing and small tests only. In this shell, set `PYTHONIOENCODING=utf-8` before printing notebook contents, or cp1252 errors on characters like `✓`.
- **torchtext is not used** (discontinued, no Python 3.13 wheels). A small `Vocab` class in the notebook replaces `build_vocab_from_iterator` and keeps the same ordering.
- The user edits in Colab and then downloads the notebook into this repo. **The local copy may be behind Colab.** Check `git status` before editing, and ask before overwriting if it looks stale.

## Main notebook: pipeline and key decisions

1. Setup: `pip install gensim rouge-score`, mount Drive, imports, `SEED = 42` (random/numpy/torch).
2. Load `summarization_english_cleaned.csv`. `SITES = None` means all sites; `BD_SITES` excludes the Guardian.
3. `clean_text` keeps punctuation (HTML unescape, strip tags, NFKC, straighten quotes). No stopword removal and no lemmatization.
4. Tokenize with NLTK `word_tokenize` (needs `punkt` + `punkt_tab`). Everything is lowercased to match GloVe 6B. **Target = headline + key sentence** (`Headline` + `Summary`). No site tags (user's decision).
5. **Shared vocabulary for encoder and decoder, built from the train split only**, `MIN_FREQ = 10` (~47k words; summary `<unk>` ≈ 1.6%).
6. `ARTICLE_MAX_LEN = 500` (fixed truncation; news leads carry the key facts). `SUMMARY_MAX_LEN` = train 90th percentile + 1 for `<eos>`.
7. GloVe 300d embeddings with a lowercase fallback. Missing words get random vectors at GloVe scale. `freeze=False`.
8. Splits come from the CSV's `split` column. `BATCH_SIZE = 128`. `test_loader` is unshuffled, so it lines up with `test_rows`.
9. Models: `Seq2SeqModel` (uni), `Seq2SeqBeamModel` / `beam_decode` (beam search on uni weights, no separate training), `BiSeq2SeqModel` (bidirectional encoder with bridge layers to the decoder size). All use `batch_first=True`, packed sequences and masked attention.
10. Training Setup: `hidden_dim 512`, `n_layers 2`, `dropout 0.4`, Adam `lr 2e-3`, ReduceLROnPlateau (factor 0.5, patience 2), early stopping `PATIENCE = 5`, AMP (bf16 on L4), teacher forcing 0.5. Checkpoints go to Drive.
11. Evaluation: `decode` (greedy) or `beam_decode` (beam). Both block `<unk>`, `<eos>` before `min_len=5`, immediate repeats and repeated 3-grams. Scored with **Google `rouge-score`** (`use_stemmer=True`) + corpus BLEU-4, **per site and overall, next to a lead-2 baseline**. **References come from `test_rows["Summary"]`** (original text), not the id tensors, which would contain `<unk>`.

### How the notebook is operated (users get confused here)

- **`MODEL_NAME` selects the model class and the checkpoint files.** `build_training_objects()` builds `BiSeq2SeqModel` only if the name **starts with** `bi`. Anything else is unidirectional. Checkpoints are `{MODEL_NAME}_best.pth` (weights) and `{MODEL_NAME}_last.pth` (full resume state). Names used so far include `seq2seq_uni_greedy` and `bi_seq2seq_greedy`.
- **Call A (Start Fresh)** builds an untrained model and **renames existing checkpoints for that name to `_old.pth`**. Never run it just to evaluate.
- **Call B (Resume)** loads `_last.pth` and continues training. To train longer, raise `NUM_EPOCHS`, run Training Setup, then Call B, then the Training Loop.
- **Evaluate only:** run all cells through the model cells → Loss → Training Setup (correct `MODEL_NAME`) → **Model Loading** → Evaluation. Skip Call A, Call B and the Training Loop.
- Greedy vs beam is chosen in the evaluation and summary cells. The user deliberately keeps both `decode(...)` and `beam_decode(...)` lines there and comments one out by hand. Don't "clean this up" without asking.
- Beam search needs no retraining. `beam_decode(..., beam_width=1)` matches greedy exactly (verified).

## Results so far

- Unidirectional, greedy, old `rouge` package (Dec 1): overall R1 38.16 / R2 16.18 / RL 35.89 / BLEU-4 16.78, against lead-2 at 40.84 / 20.59 / 36.97. Below lead-2 overall.
- Unidirectional retrained 35 epochs with the train-only vocab: val loss 4.60 (ppl 99) and still falling. The user then resumed it for more epochs.
- The bidirectional model gave the best results (Dec 4). New numbers, with `rouge-score` and original-text references, are **not comparable** with the older ones. Re-run every model and lead-2 under the same evaluation before quoting anything.

## Paper direction (agreed in earlier sessions)

- The from-scratch LSTM won't be the headline result in 2026. The likely contribution is the **cleaned financial-news digest dataset/benchmark**, with from-scratch models as baselines next to pretrained ones (BART/PEGASUS/Flan-T5 for English, BanglaT5/mT5 for Bangla) and possibly a zero-shot LLM.
- Copyright: release URLs, splits and scripts, not the article text.
- Bangla ROUGE: Google `rouge-score` drops non-Latin characters, so all scores come out 0. Use the multilingual fork from csebuetnlp/xl-sum (`lang="bengali"`) or a custom tokenizer.
- Tune beam settings on the validation set, never the test set.

## Working with this user

- They are relearning the material (last touched in 2023) and often ask conceptual "why" questions. Explain plainly, with small concrete examples tied to their own code.
- They like **cell-by-cell advice**. After editing the notebook, **name exactly which cells changed and give the code**, because they copy the changes into Colab by hand.
- Keep notebook edits minimal and targeted. When editing `.ipynb` JSON from a script, write with `indent=2, ensure_ascii=False` so the diff contains only the change.
- They commit straight to `main` on `origin` (GitHub `FinSumm_FinTrans_Seq2Seq`) and ask explicitly when they want commit/push.
