# Model Improvements: Seq2Seq + Bahdanau Attention (English Financial News)

This document records what was wrong with the first revived run of the summarization model, what was changed, and where the model stands now. For the project's goals and background, see [PROJECT_PREMISE.md](PROJECT_PREMISE.md).

## 1. Starting point

The first 2026 run used the original dataset (`summarization_english.csv`) and the original notebook.

| Metric | Score |
|---|---|
| ROUGE-1 (F1) | 18.62 |
| ROUGE-2 (F1) | 2.58 |
| ROUGE-L (F1) | 17.38 |
| BLEU-1 | 16.90 |
| BLEU-4 | 1.33 |

Validation perplexity was about 740, and early stopping ended training at epoch 11 (best epoch: 6).

The generated summaries were mostly repeated common words:

> **Reference:** Stuart Rose flags change in consumer behaviour and says No 10's priority is to get inflation down
> **Generated:** Supermarkets are to to to to to to to to to to to to

## 2. What was wrong

| Problem | Effect |
|---|---|
| The `Summary` column meant different things on different sites (headline + sentence on two sites, a sentence only on the others) | The model was learning several different targets at once |
| In about 90% of bdnews24 rows, the summary sentence had been cut out of the article by the scraper | The model was asked to produce text it never saw |
| Noise: cartoons and photo captions with no article, teaser summaries, opinion columns, duplicates | Training signal the model could not learn from |
| Greedy decoding with no limits on repetition | Once unsure, the model repeated the most common words ("the", "to") |
| Validation loss measured without teacher forcing | A noisy signal: one shifted word made every later word count as wrong. Early stopping reacted to noise and stopped too early |
| Mixed-case vocabulary ("The" and "the" as separate words), while GloVe 6B is lowercase only | Wasted vocabulary slots and split the training signal |

## 3. Changes

### 3.1 Data (`summarization_english_cleaned.csv`)

Built by [clean_dataset.py](clean_dataset.py) from the original `summarization_english.csv`.

- Removed the headline from the start of dhakatribune and bdnews24 summaries.
- Put the missing lead sentence back into 4,951 bdnews24 articles.
- Removed newser (teaser summaries), articles under 80 words, summaries under 5 words, summaries with more than 50% of words not in the article, duplicates, and 1,883 Guardian opinion columns and blogs.
- Added a fixed train/val/test split (80/10/10), balanced by site. Every experiment is evaluated on the same test rows.
- Result: 45,485 → 42,571 rows.

### 3.2 Target format

Every target is now one **digest entry**: the headline, then the key sentence. This matches the end product (a daily digest of financial news) and uses the headline for every site, not only the two that included it before.

> budget fy21: cigarettes to become costlier. the finance minister proposes increasing supplementary duty

All text is lowercased, to match GloVe 6B and shrink the vocabulary.

### 3.3 Training

| Setting | Before | After | Why |
|---|---|---|---|
| Validation teacher forcing | 0.0 | 1.0 | Stable signal for early stopping and the learning-rate scheduler |
| Batch size | 32 | 128 | Better GPU use on the L4 |
| Learning rate | 0.001 | 0.002 | Scaled up for the larger batch |
| Dropout | 0.3 | 0.4 | The model overfitted from epoch 6 |
| Weight decay | none | 1e-6 | Same reason |
| Mixed precision | fp16 | bf16 on L4 | No loss scaling needed |
| Checkpoints | local disk | Google Drive, saved every epoch, with resume | Colab disconnects no longer lose progress |
| Fresh start | reused the trained embedding | rebuilds the embedding from GloVe | A "fresh" run really starts from scratch |

Validation measures how well the model predicts the next word. How good its own generated summaries are is measured separately with ROUGE, at test time.

### 3.4 Decoding

Greedy decoding (always taking the most likely word) was replaced by constrained greedy decoding:

- the model may not output `<unk>`,
- it may not end before 5 words,
- it may not repeat the previous word,
- it may not repeat any 3-word phrase it has already produced.

These rules remove the "to to to" loops. They don't teach the model anything new: they stop the decoder from choosing repetitive outputs.

### 3.5 Evaluation

- ROUGE-1, ROUGE-2, ROUGE-L and BLEU-4 are reported **per site** as well as overall, because the sites have very different summary styles.
- A **lead-2 baseline** (the article's first two sentences, used as the summary) is reported next to the model. A summarization model is only useful if it beats this simple baseline.

## 4. Current results

Unidirectional model, all sites, test set of 4,259 articles. Target: headline + key sentence.

| Site | n | Model R1 | R2 | RL | BLEU-4 | Lead-2 R1 | R2 | RL |
|---|---|---|---|---|---|---|---|---|
| bdnews24 | 546 | 71.11 | 53.18 | 69.96 | 50.55 | 72.03 | 61.83 | 71.14 |
| dhakatribune | 1490 | 37.18 | 15.27 | **34.83** | 15.23 | 37.25 | 16.00 | 33.43 |
| tbsnews | 26 | 34.07 | 8.49 | 30.01 | 6.25 | 37.59 | 12.31 | 31.71 |
| thedailystar | 88 | 67.45 | 49.12 | 65.60 | 46.67 | 77.80 | 69.66 | 77.48 |
| theguardian | 2109 | 29.15 | 5.97 | 26.66 | 3.21 | 33.80 | 11.22 | 29.00 |
| **All** | 4259 | 38.16 | 16.18 | 35.89 | 16.78 | 40.84 | 20.59 | 36.97 |

The scores in section 1 and section 4 are **not directly comparable**: the data, the target format and the test set all changed. The clearest sign of progress is in the outputs. The model now writes readable, on-topic digest entries instead of repeated words.

Example:

> **Reference:** us imposes sanctions for violations of russia oil price cap. the treasury also said it had taken steps to bar the import of certain categories of diamonds mined in russia
> **Generated:** us sanctions russian sanctions on russian oil, russian treasury. the treasury department said on wednesday it had put sanctions on three entities based in the united arab emirates (uae) and one jet registered by stimulating for

## 5. What the results show

- **The model is still below the lead-2 baseline overall** (ROUGE-1 38.2 vs 40.8). It roughly matches lead-2 on dhakatribune (and beats it on ROUGE-L), but trails it on the other sites.
- **The second sentence is mostly copied from the article's opening,** which is a reasonable strategy for news, where the key facts usually come first.
- **The headline part is the weak point.** It is often ungrammatical ("sbi's india's net profit growth in% in").
- **Rare words get replaced with wrong ones.** Because `<unk>` is banned during decoding, the model substitutes a similar-looking common word: "liberia" became "stimulating", "tanker" became "jet", "thursday" became "wednesday". In a financial digest, wrong names, numbers and dates are the most harmful kind of error.
- **Numbers are lost.** Many numbers fall below the vocabulary's frequency cutoff and become `<unk>` ("$1.72 billion" → "$billion").
- **Some outputs stop mid-sentence,** because they reach the maximum output length.

## 6. Next steps

In order of expected impact:

1. **Pointer-generator with coverage** (See et al., 2017). The model can copy words directly from the article, so names, numbers and rare words survive, and coverage reduces repetition. This targets the most harmful errors above.
2. **Beam search** (beam width 4–5, with length normalization) instead of greedy decoding. Better-formed outputs at no training cost.
3. **Bidirectional encoder.** Already implemented (`BiSeq2SeqModel`); set `MODEL_NAME = "bi_digest_all"`.
4. **The experiment without the Guardian** (`SITES = BD_SITES`), to see whether Guardian data helps or hurts the Bangladeshi digests.
5. **A small Transformer trained from scratch,** as a stronger from-scratch comparison for the paper.
