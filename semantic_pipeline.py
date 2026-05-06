"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_and_preprocess(filepath):
    """Load the climate articles dataset and prepare texts for processing.

    Args:
        filepath: Path to the CSV file (e.g., 'data/climate_articles.csv').

    Returns:
        pandas DataFrame with at least columns: 'text', plus any
        preprocessing columns you add (e.g., cleaned text).
    """
    df = pd.read_csv(filepath)

    # Remove rows where text is missing
    df = df.dropna(subset=["text"]).copy()

    # Make sure text is string and remove extra spaces
    df["text"] = df["text"].astype(str).str.strip()

    # Remove empty text rows
    df = df[df["text"] != ""]

    # Recommended: keep English only because spaCy model is English
    if "language" in df.columns:
        df = df[df["language"] == "en"].copy()
    
    # Reset index so text_index matches the list position
    df = df.reset_index(drop=True)

    return df


def run_ner(texts):
    """Run named entity recognition on a list of texts using spaCy.

    Args:
        texts: List of strings to process.

    Returns:
        pandas DataFrame with columns: 'text_index', 'entity_text',
        'entity_label'. Each row is one extracted entity.
    """
    nlp = spacy.load("en_core_web_sm")

    rows = []

    for i, text in enumerate(texts):
        doc = nlp(text)

        for ent in doc.ents:
            rows.append({
                "text_index": i, "entity_text": ent.text, "entity_label": ent.label_
            })
    
    return pd.DataFrame(rows, columns=["text_index", "entity_text", "entity_label"])


def compute_embeddings(texts, tokenizer, model):
    """Compute DistilBERT embeddings for a list of texts.

    Tokenize each text, pass through the model, and mean-pool the
    last hidden state to produce a single vector per text.

    Args:
        texts: List of strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.

    Returns:
        numpy array of shape (n_texts, 768).
    """
    import torch

    embeddings = []

    model.eval()

    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            outputs = model(**inputs)

            # Shape: batch_size x sequence_length x hidden_size
            last_hidden_state = outputs.last_hidden_state

            # Use attention mask so padding tokens are not included in average
            attention_mask = inputs["attention_mask"]
            mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()

            # Mean pooling
            summed_embeddings = torch.sum(last_hidden_state * mask, dim=1)
            token_counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_embedding = summed_embeddings / token_counts

            embeddings.append(mean_embedding.squeeze().cpu().numpy())

    return np.array(embeddings)


def semantic_search(query, corpus_embeddings, corpus_texts, top_k=5):
    """Find the top-k most similar texts to the query using cosine similarity.

    Args:
        query: numpy array of shape (768,) — the query embedding.
        corpus_embeddings: numpy array of shape (n, 768) — corpus embeddings.
        corpus_texts: List of strings — the original texts.
        top_k: Number of results to return.

    Returns:
        List of (text, similarity_score) tuples, sorted by similarity descending.
    """
    # Make query 2D: (1, 768)
    query = query.reshape(1, -1)

    # Normalize query and corpus embeddings
    query_norm = query / np.linalg.norm(query, axis=1, keepdims=True)
    corpus_norm = corpus_embeddings / np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)

    # Cosine similarity = dot product of normalized vectors
    similarities = np.dot(corpus_norm, query_norm.T).flatten()

    # Sort from highest similarity to lowest
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append((corpus_texts[idx], float(similarities[idx])))
    
    return results

def tfidf_keyword_search(query_text, corpus_texts, top_k=5):
    """Run TF-IDF keyword search and return top-k results.

    Args:
        query_text: Raw query string.
        corpus_texts: List of document texts.
        top_k: Number of results to return.

    Returns:
        List of (text, tfidf_score) tuples sorted by TF-IDF similarity.
    """
    vectorizer = TfidfVectorizer(stop_words="english")

    # Fit TF-IDF on corpus + query together
    tfidf_matrix = vectorizer.fit_transform(corpus_texts + [query_text])

    corpus_matrix = tfidf_matrix[:-1]
    query_vector = tfidf_matrix[-1]

    similarities = cosine_similarity(query_vector, corpus_matrix).flatten()

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append((corpus_texts[idx], float(similarities[idx])))
    
    return results


def hybrid_search(query_text, query_embedding, corpus_embeddings, corpus_texts, alpha=0.5, top_k=5):
    """Combine semantic search scores with TF-IDF keyword scores.

    hybrid_score = alpha * semantic_score + (1 - alpha) * tfidf_score

    Args:
        query_text: Raw query string.
        query_embedding: Query embedding from DistilBERT.
        corpus_embeddings: Document embeddings.
        corpus_texts: Original document texts.
        alpha: Weight for semantic score. Higher alpha means more semantic search.
        top_k: Number of results to return.
     Returns:
        List of dictionaries with text, semantic_score, tfidf_score, and hybrid_score.
    """
    # Semantic similarity scores
    query_embedding = query_embedding.reshape(1, -1)

    query_norm = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
    corpus_norm = corpus_embeddings / np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)

    semantic_scores = np.dot(corpus_norm, query_norm.T).flatten()

    # TF-IDF similarity scores
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus_texts + [query_text])

    corpus_matrix = tfidf_matrix[:-1]
    query_vector = tfidf_matrix[-1]

    tfidf_scores = cosine_similarity(query_vector, corpus_matrix).flatten()

    # Hybrid score
    hybrid_scores = alpha * semantic_scores + (1 - alpha) * tfidf_scores

    top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append({
            "text": corpus_texts[idx],
            "semantic_score": float(semantic_scores[idx]),
            "tfidf_score": float(tfidf_scores[idx]),
            "hybrid_score": float(hybrid_scores[idx]),
        })
    
    return results


def demonstrate_hybrid_search(corpus_df, embeddings, queries, tokenizer, model):
    """Run hybrid search for each query using multiple alpha values.

    Args:
        corpus_df: DataFrame from load_and_preprocess.
        embeddings: Corpus embeddings from compute_embeddings.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.

    Returns:
        Dictionary mapping each query to alpha-based hybrid results.
    """
    corpus_texts = corpus_df["text"].tolist()
    alpha_values = [0.3, 0.5, 0.7, 1.0]

    hybrid_results = {}

    for query in queries:
        query_embedding = compute_embeddings([query], tokenizer, model)[0]

        query_results = {}

        for alpha in alpha_values:
            results = hybrid_search(
                query_text=query,
                query_embedding=query_embedding,
                corpus_embeddings=embeddings,
                corpus_texts=corpus_texts,
                alpha=alpha,
                top_k=5
            )

            query_results[alpha] = results
        
        hybrid_results[query] = query_results
    
    return hybrid_results


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """Enrich semantic search results with NER entities.

    For each search result, look up its position in corpus_texts to get the
    text_index, then attach the matching entities from entity_df.

    Args:
        search_results: List of (text, score) tuples from semantic_search.
        entity_df: DataFrame from run_ner with columns:
                   'text_index', 'entity_text', 'entity_label'.
        corpus_texts: List of strings — the original corpus passed to
                      run_ner. Used to map a result text to its text_index.

    Returns:
        List of dictionaries, each with keys:
        'text', 'similarity', 'entities' (list of {'text': ..., 'label': ...}).
    """
    enriched = []

    for text, score in search_results:
        text_index = corpus_texts.index(text)

        matching_entities = entity_df[entity_df["text_index"] == text_index]

        entities = []

        for _, row in matching_entities.iterrows():
            entities.append({
                "text": row["entity_text"], "label": row["entity_label"]
            })
        
        enriched.append({
            "text": text, "similarity": float(score), "entities": entities
        })
    
    return enriched


def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries,
                         tokenizer, model):
    """Run the full pipeline demonstration on example queries.

    For each query string:
    1. Compute the query embedding (using the injected tokenizer and model)
    2. Perform semantic search against the corpus embeddings
    3. Enrich results with entities

    Args:
        corpus_df: DataFrame from load_and_preprocess.
        entity_df: DataFrame from run_ner.
        embeddings: numpy array of shape (n, 768) from compute_embeddings.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer (already loaded by the caller).
        model: Hugging Face model in eval mode (already loaded by the caller).

    Returns:
        Dictionary mapping each query string to its enriched results list.
    """
    corpus_texts = corpus_df["text"].tolist()

    all_results = {}

    for query in queries:
        query_embedding = compute_embeddings([query], tokenizer, model)[0]

        search_results = semantic_search(
            query_embedding, embeddings, corpus_texts, top_k=5
        )

        enriched_results = enrich_with_entities(
            search_results, entity_df, corpus_texts
        )

        all_results[query] = enriched_results

    return all_results


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # Load and preprocess
    df = load_and_preprocess("data/climate_articles.csv")
    if df is not None:
        texts = df["text"].tolist()
        print(f"Loaded {len(texts)} texts")

        # NER
        entities = run_ner(texts)
        if entities is not None:
            print(f"Extracted {len(entities)} entities")

        # Embeddings
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval()
        embs = compute_embeddings(texts, tokenizer, model)
        if embs is not None:
            print(f"Embedding matrix shape: {embs.shape}")

        # Demo queries
        with open("data/example_queries.txt") as f:
            queries = [line.strip() for line in f if line.strip()]

        if embs is not None and entities is not None:
            results = demonstrate_pipeline(
                df, entities, embs, queries, tokenizer, model
            )
            if results:
                for q, enriched in results.items():
                    print(f"\nQuery: {q}")
                    for r in enriched[:3]:
                        print(f"  Score: {r['similarity']:.4f}")
                        print(f"  Text: {r['text'][:100]}...")
                        print(f"  Entities: {r['entities'][:5]}")

            print("\n" + "=" * 70)
            print("TIER 1 HYBRID SEARCH RESULTS")
            print("=" * 70)

            hybrid_results = demonstrate_hybrid_search(
                df, embs, queries, tokenizer, model
            )

            for query, alpha_results in hybrid_results.items():
                print(f"\nQuery: {query}")
                print("-" * 70)

                previous_order = None

                for alpha, results_list in alpha_results.items():
                    print(f"\nAlpha = {alpha}")
                    current_order = []

                    for rank, result in enumerate(results_list, start=1):
                        text_preview = result["text"][:90].replace("\n", " ")
                        current_order.append(text_preview)

                        print(f"  Rank {rank}")
                        print(f"    Hybrid Score: {result['hybrid_score']:.4f}")
                        print(f"    Semantic Score: {result['semantic_score']:.4f}")
                        print(f"    TF-IDF Score: {result['tfidf_score']:.4f}")
                        print(f"    Text: {text_preview}...")

                    if previous_order is not None:
                        changed = current_order != previous_order

                        if changed:
                            print("  Position changes: Yes, ranking changed from previous alpha.")
                        else:
                            print("  Position changes: No, ranking stayed the same as previous alpha.")

                    previous_order = current_order
