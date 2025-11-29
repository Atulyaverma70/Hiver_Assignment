# -------------------------------------------------------
# Author: Atulya Verma
# Hiver Assignment - Part C: Mini-RAG for Knowledge Base Answering
# -------------------------------------------------------

import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# STEP 1: Load Knowledge Base Articles

def load_kb_articles(kb_folder):
    """Load all KB article text files from the folder."""
    kb_data = {}
    for file in os.listdir(kb_folder):
        if file.endswith(".txt"):
            with open(os.path.join(kb_folder, file), "r", encoding="utf-8") as f:
                kb_data[file] = f.read()
    return kb_data

# STEP 2: Create Embeddings and Index

def create_kb_embeddings(kb_data, model_name="all-MiniLM-L6-v2"):
    """Convert KB articles into vector embeddings."""
    model = SentenceTransformer(model_name)
    article_texts = list(kb_data.values())
    article_names = list(kb_data.keys())
    embeddings = model.encode(article_texts, convert_to_numpy=True, normalize_embeddings=True)
    return model, article_names, embeddings

# STEP 3: Retrieve the Most Relevant Articles
def retrieve_articles(query, model, article_names, embeddings, top_k=2):
    """Retrieve top relevant KB articles for a given query."""
    query_vector = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    similarities = cosine_similarity(query_vector, embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    retrieved = [(article_names[i], float(similarities[i])) for i in top_indices]
    return retrieved

# STEP 4: Generate Simple Answers

def generate_answer(query, retrieved_articles, kb_data):
    """Generate a basic answer using retrieved article summaries."""
    combined_context = " ".join([kb_data[name] for name, _ in retrieved_articles])
    # Simple heuristic: extract most relevant sentences
    sentences = combined_context.split(". ")
    answer = ""
    for sent in sentences:
        if any(word.lower() in sent.lower() for word in query.lower().split()):
            answer += sent.strip() + ". "
    if not answer:
        answer = sentences[0].strip() + "."
    # Confidence score (average of similarities)
    confidence = np.mean([score for _, score in retrieved_articles])
    return answer.strip(), confidence

# STEP 5: Full RAG Flow

def mini_rag_pipeline(kb_folder, queries):
    kb_data = load_kb_articles(kb_folder)
    model, article_names, embeddings = create_kb_embeddings(kb_data)

    for query in queries:
        print(f"\n=== QUERY: {query} ===")
        retrieved = retrieve_articles(query, model, article_names, embeddings, top_k=2)
        answer, confidence = generate_answer(query, retrieved, kb_data)

        print("\nRetrieved Articles:")
        for name, score in retrieved:
            print(f" - {name} (similarity: {score:.3f})")

        print("\nGenerated Answer:")
        print(f"{answer}")
        print(f"\nConfidence Score: {confidence:.3f}")
        print("-" * 70)

# Main Execution

if __name__ == "__main__":
    queries = [
        "How do I configure automations in Hiver?",
        "Why is CSAT not appearing?"
    ]

    # Corrected Path 
    kb_folder = os.path.join("kb_articles")
    mini_rag_pipeline(kb_folder, queries)
