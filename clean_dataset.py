"""
Build summarization_english_cleaned.csv from summarization_english.csv.

Usage:
    python clean_dataset.py [input_csv] [output_csv]

Defaults:
    input  = E:\\CSE400\\summarization_english.csv
    output = E:\\CSE400\\summarization_english_cleaned.csv

Steps (see MODEL_IMPROVEMENTS.md, section 3.1, for the reasons):
    1. Normalize text (HTML entities, tags, unicode, curly quotes, whitespace).
    2. Remove the headline that dhakatribune / bdnews24 copied into the start of the summary.
    3. bdnews24: put back the lead sentence the scraper cut from the article.
    4. Drop newser (one-line teaser summaries).
    5. Drop articles under 80 words and summaries under 5 words.
    6. Drop summaries with more than 50% of their words missing from the article.
    7. Drop duplicate articles and duplicate headlines.
    8. Assign a fixed 80/10/10 train/val/test split, stratified by site.
    9. Drop Guardian opinion columns and blogs.

The split is assigned before step 9 on purpose: this reproduces the published file exactly,
and the remaining rows keep the split they had before the opinion pieces were removed.
"""
import html
import re
import sys
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

SRC = sys.argv[1] if len(sys.argv) > 1 else r"E:\CSE400\summarization_english.csv"
DST = sys.argv[2] if len(sys.argv) > 2 else r"E:\CSE400\summarization_english_cleaned.csv"

df = pd.read_csv(SRC)
n_start = len(df)
log = {}


def drop(mask, reason):
    global df
    log[reason] = int(mask.sum())
    df = df[~mask].reset_index(drop=True)


# 1. Normalize text
def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"[‘’]", "'", text)
    return " ".join(text.split())


for col in ["Article", "Summary", "Headline"]:
    df[col] = df[col].apply(clean_text)

df["site"] = df["URL"].str.extract(r"https?://(?:www\.)?([^/.]+)")[0]


# 2. Remove the headline from the start of the summary
def strip_headline(row):
    s, h = row["Summary"].strip(), row["Headline"].strip()
    if s.startswith(h):
        s = s[len(h):].lstrip(" .:")
    return s


df["Summary"] = df.apply(strip_headline, axis=1)

# 3. bdnews24: restore the lead sentence that was cut from the article
lead_missing = (df["site"] == "bdnews24") & ~df.apply(lambda r: r["Summary"][:60] in r["Article"], axis=1)
df.loc[lead_missing, "Article"] = df.loc[lead_missing, "Summary"] + " " + df.loc[lead_missing, "Article"]

# 4. Drop newser
drop(df["site"] == "newser", "newser (teaser summaries)")

# 5. Drop very short articles and summaries
words = lambda s: re.findall(r"[a-z0-9]+", s.lower())
drop((df["Article"].map(lambda s: len(words(s))) < 80).values, "article < 80 words (cartoons, photo captions)")
drop((df["Summary"].map(lambda s: len(words(s))) < 5).values, "summary < 5 words")


# 6. Drop summaries mostly about things not in the article
def novel_ratio(row):
    s, a = words(row["Summary"]), set(words(row["Article"]))
    return sum(w not in a for w in s) / max(len(s), 1)


drop((df.apply(novel_ratio, axis=1) > 0.5).values, "summary > 50% words not in article")

# 7. Drop duplicates
drop(df["Article"].str[:200].duplicated().values, "duplicate article")
drop(df["Headline"].duplicated().values, "duplicate headline")

# 8. Fixed split, stratified by site
train_idx, temp_idx = train_test_split(df.index, test_size=0.2, random_state=42, stratify=df["site"])
val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42, stratify=df.loc[temp_idx, "site"])
df["split"] = "train"
df.loc[val_idx, "split"] = "val"
df.loc[test_idx, "split"] = "test"

# 9. Drop Guardian opinion columns and blogs
opinion = (df["site"] == "theguardian") & df["URL"].str.contains(
    r"theguardian\.com/[^/]+/(?:[^/]*blog[^/]*|nils-pratley-on-finance|shortcuts|poverty-matters"
    r"|greenslade|the-northerner)/",
    regex=True,
)
drop(opinion.values, "guardian opinion columns and blogs")

df.to_csv(DST, index=False, encoding="utf-8")

print(f"bdnews24 articles with lead restored: {int(lead_missing.sum())}")
for reason, count in log.items():
    print(f"  removed {count:>5}  {reason}")
print(f"rows: {n_start} -> {len(df)}")
print(pd.crosstab(df["site"], df["split"]))
print(f"saved {DST}")
