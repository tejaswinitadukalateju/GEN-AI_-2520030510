"""Compare TF-IDF, BM25 and sentence-transformers retrieval on course-material queries."""
import argparse, math, os, re, time
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in ENGLISH_STOP_WORDS]

def tfidf_retriever(docs):
    vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, sublinear_tf=True)
    matrix = vec.fit_transform(docs)
    return lambda q: (matrix @ vec.transform([q]).T).toarray().ravel()

def bm25_retriever(docs, k1=1.5, b=0.75):
    tfs = [Counter(tokenize(d)) for d in docs]
    lengths = np.array([sum(tf.values()) for tf in tfs], dtype=float)
    df = Counter(t for tf in tfs for t in tf)
    n, avg = len(docs), max(lengths.mean(), 1.0)
    def score(q):
        out = np.zeros(n)
        for t in tokenize(q):
            if t not in df:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            f = np.array([tf[t] for tf in tfs], dtype=float)
            out += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * lengths / avg))
        return out
    return score

def embedding_retriever(docs, model_name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    emb = model.encode(docs, normalize_embeddings=True)
    return lambda q: emb @ model.encode([q], normalize_embeddings=True)[0]

def evaluate(ranked, relevant):
    hits = [1 if d in relevant else 0 for d in ranked]
    first = next((i for i, h in enumerate(hits) if h), None)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits[:5]))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), 5)))
    return {"P@1": hits[0] if hits else 0,
            "Recall@3": sum(hits[:3]) / len(relevant) if relevant else 0,
            "MRR": 0 if first is None else 1 / (first + 1),
            "nDCG@5": dcg / idcg if idcg else 0}

def main():
    ap = argparse.ArgumentParser(description="Compare course-material retrieval methods.")
    ap.add_argument("--model", default="all-MiniLM-L6-v2",
                    help="Sentence-Transformers model name.")
    ap.add_argument("--skip-embeddings", action="store_true",
                    help="Run TF-IDF and BM25 only (no model download needed).")
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    docs = pd.read_csv("data/documents.csv")
    queries = pd.read_csv("data/queries.csv")
    texts, ids = docs.text.astype(str).tolist(), docs.doc_id.astype(str).tolist()
    builders = {"TF-IDF": lambda: tfidf_retriever(texts),
                "BM25": lambda: bm25_retriever(texts)}
    if not args.skip_embeddings:
        builders["SentenceTransformer"] = lambda: embedding_retriever(texts, args.model)
    rows = []
    for name, build in builders.items():
        score = build()
        for q in queries.itertuples(index=False):
            start = time.perf_counter()
            scores = score(q.query)
            ms = (time.perf_counter() - start) * 1000
            order = [i for i in np.argsort(-scores, kind="stable")
                     if name == "SentenceTransformer" or scores[i] > 0]
            ranked = [ids[i] for i in order] or ["none"]
            relevant = set(str(q.relevant).split(";"))
            rows.append({"method": name, "query_id": q.query_id, "type": q.type,
                         "query": q.query, "top3": " ".join(ranked[:3]),
                         "relevant": q.relevant, "ms": ms, **evaluate(ranked, relevant)})
    os.makedirs("results", exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv("results/per_query.csv", index=False)
    cols = ["P@1", "Recall@3", "MRR", "nDCG@5", "ms"]
    res.groupby("method", sort=False)[cols].mean().round(3).to_csv("results/summary.csv")
    res.groupby(["method", "type"], sort=False)[cols].mean().round(3).to_csv("results/summary_by_type.csv")
    print("Overall results:\n", res.groupby("method", sort=False)[cols].mean().round(3))
    pivot = res.pivot_table(index="type", columns="method", values="MRR", sort=False)
    ax = pivot.plot.bar(rot=0, figsize=(8, 4), ylim=(0, 1.05), ylabel="MRR",
                        title="Retrieval quality by query type")
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig("results/mrr_by_type.png", dpi=200)
    print("\nSaved CSV reports and results/mrr_by_type.png")

if __name__ == "__main__":
    main()
