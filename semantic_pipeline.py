"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy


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
