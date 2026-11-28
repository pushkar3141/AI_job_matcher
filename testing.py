import numpy as np
import pandas as pd
import faiss
import sentence_transformers

# preprocessing helper
def preprocess_text(text):
    if text is None:
        return ""
    return " ".join(str(text).strip().split())

# load dataset
d = pd.read_csv('/Users/pushkarkhanna/Downloads/archive-3/jobs_dataset.csv')

print(d.columns)   # optional debug

# create clean_description column
d["clean_description"] = (
    d["description"]
    .fillna("")
    .astype(str)
    .apply(preprocess_text)
)

# load embedding model
embedding_model = sentence_transformers.SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# generate embeddings
job_embeddings = embedding_model.encode(
    d["clean_description"].tolist(),
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
).astype("float32")

# create FAISS index
dimension = job_embeddings.shape[1]

faiss_index = faiss.IndexFlatIP(dimension)

faiss_index.add(job_embeddings)

print(f"Semantic index ready! Total jobs indexed: {faiss_index.ntotal}")