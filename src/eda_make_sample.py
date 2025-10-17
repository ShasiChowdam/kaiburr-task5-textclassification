# src/eda_make_sample.py
import os, re, math, json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === EDIT THIS: point to your downloaded CFPB CSV ===
CSV_PATH = r"D:\Datasets\complaints.csv"  # <-- change to your path

# Outputs
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
OUT_SAMPLE = os.path.join(DATA_DIR, "complaints_sample.csv")

# Categories mapping required by the task
CATEGORY_MAP = {
    "credit reporting, repair, or other": 0,
    "debt collection": 1,
    "consumer loan": 2,
    "mortgage": 3,
}

# Read in chunks if file is huge; otherwise set CHUNKSIZE=None to read whole file
CHUNKSIZE = 100_000     # safe default; change to None if your file is small
MAX_PER_CLASS = 3000    # cap per class for a manageable, balanced sample (tweak: 1500–5000)

TEXT_COL_CANDIDATES = [
    "consumer_complaint_narrative",
    "complaint_what_happened",
    "complaint_narrative",
    "narrative",
    "description",
    "details",
]

def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def find_text_and_product_cols(df: pd.DataFrame):
    # product column
    product_col = None
    for cand in ("product","Product","product_name","productcategory"):
        if cand in df.columns:
            product_col = cand
            break
    if product_col is None:
        raise ValueError(f"No product column found. Columns: {list(df.columns)[:20]}")

    # text column (case-insensitive)
    lower_map = {c.lower(): c for c in df.columns}
    for cand in TEXT_COL_CANDIDATES:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()], product_col

    # fallback: any column containing these keywords
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ("narrative","complaint","description","what_happened","details","summary","story","text")):
            return c, product_col

    raise ValueError(f"No narrative/text-like column found. Columns: {list(df.columns)[:25]}")

def load_iter():
    if CHUNKSIZE:
        return pd.read_csv(CSV_PATH, low_memory=False, chunksize=CHUNKSIZE)
    else:
        return [pd.read_csv(CSV_PATH, low_memory=False)]

def main():
    print("Scanning CSV...")
    collected = []
    per_label = {v: 0 for v in CATEGORY_MAP.values()}
    text_col_seen, product_col_seen = None, None

    for i, chunk in enumerate(load_iter(), 1):
        if text_col_seen is None:
            text_col_seen, product_col_seen = find_text_and_product_cols(chunk)
            print(f"Using text column: {text_col_seen}")
            print(f"Using product column: {product_col_seen}")

        use = chunk[[product_col_seen, text_col_seen]].rename(
            columns={text_col_seen: "text", product_col_seen: "product"}
        )
        use["product_norm"] = use["product"].astype(str).str.strip().str.lower()
        use = use[use["product_norm"].isin(CATEGORY_MAP.keys())].copy()
        use["label"] = use["product_norm"].map(CATEGORY_MAP)

        use["text"] = use["text"].map(basic_clean)
        use = use.dropna(subset=["text"])
        use = use[use["text"].str.len() > 15]

        # cap per class to balance
        rows = []
        for _, row in use.iterrows():
            lab = int(row["label"])
            if per_label[lab] < MAX_PER_CLASS:
                rows.append(row)
                per_label[lab] += 1
        if rows:
            collected.append(pd.DataFrame(rows))

        # stop if all caps reached
        if all(per_label[k] >= MAX_PER_CLASS for k in per_label):
            print("Reached cap for all classes; stopping early.")
            break

        if i % 5 == 0:
            print(f"Processed {i} chunk(s)... counts so far: {per_label}")

    if not collected:
        raise SystemExit("No rows collected. Check column names or lower filters.")

    df = pd.concat(collected, ignore_index=True)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # === EDA (simple & fast) ===
    # 1) Class distribution
    counts = df["label"].value_counts().sort_index()
    name_by_id = {v:k for k,v in CATEGORY_MAP.items()}
    plt.figure(figsize=(7,4))
    sns.barplot(x=[name_by_id[i] for i in counts.index], y=counts.values)
    plt.xticks(rotation=20, ha="right")
    plt.title("Class Distribution (sample)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_class_distribution.png"))
    plt.close()

    # 2) Text length distribution
    lens = df["text"].str.split().map(len)
    plt.figure(figsize=(7,4))
    sns.histplot(lens, bins=60)
    plt.title("Text Length Distribution (tokens)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_text_length.png"))
    plt.close()

    # Save EDA summary
    summary = {
        "rows": int(len(df)),
        "by_label": {int(k): int(v) for k, v in counts.to_dict().items()},
        "max_per_class": MAX_PER_CLASS
    }
    with open(os.path.join(OUT_DIR, "00_eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save sample for modeling
    df[["product_norm","text","label"]].to_csv(OUT_SAMPLE, index=False, encoding="utf-8")
    print(f"\nSaved sample → {OUT_SAMPLE}")
    print("Counts:", counts.to_dict())
    print("EDA charts saved in:", OUT_DIR)

if __name__ == "__main__":
    if not os.path.exists(CSV_PATH):
        raise SystemExit(f"CSV not found at: {CSV_PATH}")
    main()
