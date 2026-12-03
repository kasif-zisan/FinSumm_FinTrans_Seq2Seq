# Financial News Summarization: Project Premise

## The problem

Many people who want to invest or make financial decisions are not financially literate, and they do not have time to follow the market closely. Market indexes show *what* moved, but news often gives earlier signals of *why* things are moving and what may happen next. Reading enough financial news to catch those signals every day is not realistic for most people.

**Goal:** give everyday people a short, readable digest of the day's important financial news, so they can get early market insight without reading every article.

## How the scope narrowed

The project started broad and was narrowed step by step to something buildable:

1. **Original idea:** an LLM that helps people with day-to-day financial decisions, aimed at people with low financial literacy. Too ambitious for the team and resources at the time.
2. **Second idea:** a pipeline in which a crawler collects the top financial news of the last 24 hours and a model summarizes it into a daily digest. Still too much to build at once.
3. **Current scope:** first build the core component, a model trained **from scratch** that summarizes financial news articles well. The crawler and digest can be built on top of it later.

## Research gap

When the project started (2023), language models trained from scratch were general-purpose. They were not specialized in financial language: market terms, economic indicators, company and policy vocabulary. Summarization models built specifically for financial news, and especially for news from Bangladeshi sources, were a gap.

## Research goal

Build a summarization model, trained from scratch, specialized for financial news, and publish a paper that:

- presents the model and the financial news dataset it was trained on,
- compares it with contemporary models.

## History

- **2023:** a Seq2Seq model with Bahdanau attention was built and trained. Its output was poor (mostly repeated common words), so the paper was not written.
- **2026:** the project was revived. Work so far: find out why the model failed, and improve both the data and the model. See [MODEL_IMPROVEMENTS.md](MODEL_IMPROVEMENTS.md) for what was changed and the current results.

## What the model should produce

The output must serve the end reader: someone scanning a digest of the day's financial news. Each article becomes one short digest entry that tells the reader what happened and the key detail. The headline and summary data in the dataset should be used toward that single target, not as unrelated side tasks.

## Dataset

`summarization_english.csv`: 45,485 English news articles scraped from 6 sites, with columns `URL, Headline, Summary, Article`. About 93% of the articles come from business, economy or money sections.

| Site | Rows | Section | What the `Summary` column contains |
|---|---|---|---|
| theguardian.com | 23,167 | business, money | A standfirst: a rephrased subtitle, rarely copied from the article |
| dhakatribune.com | 15,312 | business | Headline + one sentence from the article |
| bdnews24.com | 5,499 | economy | Headline + the article's lead sentence, which the scraper removed from the article |
| thedailystar.net | 904 | business | The article's first sentence, copied word for word |
| newser.com | 336 | mixed | A short teaser |
| tbsnews.net | 267 | economy | One sentence from the article |

### Problems found in 2026

- **Inconsistent targets:** the `Summary` column means different things on different sites. About 45% of rows start with the headline and the rest do not.
- **Missing information:** in about 90% of bdnews24 rows, the summary sentence had been removed from the article, so the model was asked to produce text it never saw.
- **Noise:** cartoons and photo captions with almost no article text, teaser-style summaries, and duplicates.

### Cleaned dataset

`summarization_english_cleaned.csv`: 42,571 rows, with columns `URL, Headline, Summary, Article, site, split`.

- The headline was removed from the start of dhakatribune and bdnews24 summaries. It is still in the `Headline` column.
- The missing lead sentence was put back into 4,951 bdnews24 articles.
- Removed: newser (336), articles under 80 words (269), summaries under 5 words (73), summaries with more than 50% of words not in the article (255), duplicates (98).
- Removed 1,883 Guardian opinion columns and blogs (e.g. nils-pratley-on-finance, economics-blog). They are commentary rather than news, and do not fit a news digest.
- `split` is a fixed train/val/test split (80/10/10), balanced by site, so experiments on subsets of the data stay comparable.

## Open questions

- **Target format:** currently headline + summary sentence as one digest entry (headline, then the key detail).
- **Comparison with contemporary models:** in 2026, contemporary models are large pretrained LLMs. A from-scratch model is unlikely to beat them on ROUGE, so the paper's claim needs to be framed carefully. Possible angles: the domain-specific dataset, model size and cost, performance on Bangladeshi financial news, and comparison against simple baselines such as copying the first sentence.
- **Bangla:** the repository also has Bangla summarization and English-to-Bangla translation notebooks. How they fit into the end product is not yet written down here.
