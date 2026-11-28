import pandas as pd
import numpy as np
from testing import embedding_model, faiss_index, d  # IMPORTANT: Import 'd' (the dataframe) from testing
from sentence_transformers import CrossEncoder

# 1. LOAD THE CROSS-ENCODER RERANKER
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def preprocess_text(text):
    if pd.isna(text): return ""
    return str(text).strip().lower()

def parse_relevant_indices(x):
    if pd.isna(x): return set()
    values = set()
    for part in str(x).split(","):
        part = part.strip()
        if part.isdigit(): values.add(int(part))
    return values

# 2. UPDATED EVALUATION WITH TWO-STAGE RERANKING
def evaluate_retrieval_with_reranking(eval_csv_path, embedding_model, faiss_index, df_jobs, K_list=(1, 3, 5, 10), faiss_k=50):
    eval_df = pd.read_csv(eval_csv_path)
    eval_df["relevant_set"] = eval_df["relevant_job_indices"].apply(parse_relevant_indices)
    
    metrics = {f"{m}@{k}": [] for m in ["precision", "recall", "mrr"] for k in K_list}
    max_k = max(K_list)

    for _, row in eval_df.iterrows():
        query = preprocess_text(row["query"])
        relevant = row["relevant_set"]
        if len(relevant) == 0: continue

        # --- STAGE 1: FAST RETRIEVAL (FAISS) ---
        bge_query = "Represent this sentence for searching relevant jobs: " + query
        query_embedding = embedding_model.encode([bge_query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        
        # Grab top 50 to cast a wide net
        _, indices = faiss_index.search(query_embedding, faiss_k)
        candidate_indices = indices[0].tolist()

        # --- STAGE 2: HIGH-PRECISION RERANKING (CROSS-ENCODER) ---
        pairs = []
        for idx in candidate_indices:
            # Failsafe: If 'combined_text' is missing, build a quick text string on the fly
            if "combined_text" in df_jobs.columns:
                job_text = str(df_jobs["combined_text"].iloc[idx])
            else:
                title = str(df_jobs["positionName"].iloc[idx]) if "positionName" in df_jobs.columns else ""
                desc = str(df_jobs["description"].iloc[idx]) if "description" in df_jobs.columns else ""
                job_text = f"Job Title: {title}. Description: {desc}"
                
            pairs.append([query, job_text]) 
            
        # Get absolute relevance scores
        cross_scores = reranker.predict(pairs)
        
        # Sort candidates based on the new, highly accurate Cross-Encoder scores
        scored_candidates = list(zip(candidate_indices, cross_scores))
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        reranked_indices = [x[0] for x in scored_candidates]

        # --- METRICS CALCULATION (Using Reranked List) ---
        for k in K_list:
            top_k_results = reranked_indices[:k]
            hits = sum(1 for idx in top_k_results if idx in relevant)

            metrics[f"precision@{k}"].append(hits / k)
            metrics[f"recall@{k}"].append(hits / len(relevant))
            
            rr = 0.0
            for rank, idx in enumerate(top_k_results, start=1):
                if idx in relevant:
                    rr = 1 / rank
                    break
            metrics[f"mrr@{k}"].append(rr)

    return {m: (np.mean(v) if v else 0.0) for m, v in metrics.items()}

# 3. RUN EVALUATION
summary = evaluate_retrieval_with_reranking(
    eval_csv_path="/Users/pushkarkhanna/Downloads/updated_eval_queries.csv",
    embedding_model=embedding_model,
    faiss_index=faiss_index,
    df_jobs=d,             # Pass the dataframe to get the text for reranking
    K_list=(1, 3, 5, 10),
    faiss_k=50             # Number of jobs to send to the reranker
)

print("\n--- Reranked Evaluation Summary ---\n")
for metric, value in summary.items():
    print(f"{metric}: {value:.4f}")