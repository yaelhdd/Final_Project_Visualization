"""
Generate an interactive word-cloud HTML file from the protests dataset.

Usage:
    python interactive_wordcloud.py

Produces: wordcloud_interactive.html
Open that file in any browser to explore protest language by year range.
"""

import base64
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from wordcloud import WordCloud

# ---------------------------------------------------------------------------
# NLTK setup
# ---------------------------------------------------------------------------
try:
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

for corpus in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(corpus, quiet=True)

LEMMATIZER = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words("english"))
EXTRA_STOPWORDS = {"protest", "protests", "protester", "protesters", "protesting"}

# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def preprocess(text):
    if pd.isna(text) or not str(text).strip():
        return ""
    tokens = word_tokenize(str(text).lower())
    tokens = [
        LEMMATIZER.lemmatize(t)
        for t in tokens
        if t.isalpha() and t not in STOP_WORDS and len(t) > 2
    ]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    csv_path = Path(__file__).parent / "data" / "protests_processed.csv"
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} rows from {csv_path}")

    df["_text"] = (
        df["Protest Name"].fillna("") + " " +
        df["Triggers"].fillna("") + " " +
        df["Motivations"].fillna("")
    ).apply(preprocess)

    years = sorted(df["Year"].dropna().astype(int).unique())

    # Pre-generate a word cloud image for every possible year range
    range_images = {}
    range_counts = {}
    total = len(years) * (len(years) + 1) // 2
    done = 0

    for i, y_start in enumerate(years):
        for y_end in years[i:]:
            key = f"{y_start}-{y_end}"
            mask = df["Year"].between(y_start, y_end)
            text = " ".join(df.loc[mask, "_text"])
            range_counts[key] = int(mask.sum())
            done += 1

            if not text.strip():
                continue

            wc = WordCloud(
                width=1200,
                height=600,
                background_color="white",
                colormap="inferno",
                max_words=150,
                collocations=False,
                stopwords=EXTRA_STOPWORDS,
                random_state=42,
            )
            wc.generate(text)

            buf = io.BytesIO()
            wc.to_image().save(buf, format="PNG")
            range_images[key] = base64.b64encode(buf.getvalue()).decode()

            print(f"\r  Generating word clouds … {done}/{total}", end="", flush=True)

    print()

    # Build HTML -----------------------------------------------------------------
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Interactive Protest Word Cloud</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
         max-width: 1000px; margin: 40px auto; padding: 0 20px; background: #fafafa; }}
  h1 {{ text-align: center; color: #333; font-size: 1.5em; }}
  .controls {{ display: flex; align-items: center; gap: 16px; justify-content: center;
               margin: 24px 0; flex-wrap: wrap; }}
  .controls label {{ font-weight: 600; color: #555; }}
  .controls input[type=range] {{ width: 200px; cursor: pointer; }}
  .year-val {{ font-size: 1.1em; font-weight: 700; color: #e25822;
               min-width: 40px; text-align: center; }}
  .cloud {{ text-align: center; }}
  .cloud img {{ max-width: 100%; border-radius: 8px;
                box-shadow: 0 2px 12px rgba(0,0,0,0.1); }}
  .info {{ text-align: center; color: #777; margin-top: 8px; font-size: 0.95em; }}
</style>
</head>
<body>
<h1>Word Cloud &ndash; Protest Triggers &amp; Motivations</h1>
<div class="controls">
  <label>From</label>
  <input type="range" id="s" min="{min(years)}" max="{max(years)}" value="{min(years)}">
  <span class="year-val" id="sl">{min(years)}</span>
  <label>To</label>
  <input type="range" id="e" min="{min(years)}" max="{max(years)}" value="{max(years)}">
  <span class="year-val" id="el">{max(years)}</span>
</div>
<div class="cloud"><img id="img" src="" alt="Word Cloud"></div>
<p class="info" id="info"></p>
<script>
const IMGS={json.dumps(range_images)};
const CNTS={json.dumps(range_counts)};
const s=document.getElementById("s"),e=document.getElementById("e"),
      sl=document.getElementById("sl"),el=document.getElementById("el"),
      img=document.getElementById("img"),info=document.getElementById("info");
function up(){{
  let a=+s.value,b=+e.value;
  if(a>b){{[a,b]=[b,a];s.value=a;e.value=b;}}
  sl.textContent=a;el.textContent=b;
  const k=a+"-"+b;
  if(IMGS[k]){{img.src="data:image/png;base64,"+IMGS[k];
    info.textContent=(CNTS[k]||0)+" protests ("+a+(a===b?"":"\u2013"+b)+")";}}
  else{{img.src="";info.textContent="No data for this range.";}}
}}
s.addEventListener("input",up);e.addEventListener("input",up);up();
</script>
</body>
</html>"""

    out_path = Path(__file__).parent / "wordcloud_interactive.html"
    out_path.write_text(html)
    print(f"Saved -> {out_path.resolve()}")
    print("Open this file in your browser.")


if __name__ == "__main__":
    main()
