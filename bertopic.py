# Import required libraries
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
import numpy as np
# Load preprocessed documents
documents = pd.read_csv('preprocessed_theses.csv')['text'].tolist()
# Configure embedding model
embedding_model = SentenceTransformer(
    'sentence-transformers/all-MiniLM-L6-v2'
)
# UMAP configuration for dimensionality reduction
# Parameters optimized through grid search
umap_model = UMAP(
    n_neighbors=15,      # Balance local/global structure
    n_components=50,     # Dimensional space for clustering
    min_dist=0.1,       # Minimum distance between points
    metric='cosine',    # Distance metric for embeddings
    random_state=42     # Reproducibility )
 
# HDBSCAN clustering configuration
hdbscan_model = HDBSCAN(
    min_cluster_size=30,        # Minimum topic size
    min_samples=10,             # Noise reduction parameter
    metric='euclidean',         # Distance metric
    cluster_selection_method='eom',  # Excess of Mass
    prediction_data=True        # Enable soft clustering
)
# Custom vectorizer for c-TF-IDF
vectorizer_model = CountVectorizer(
    ngram_range=(1, 3),    # Unigrams to trigrams
    stop_words=None,       # Already removed in preprocessing
    min_df=5,              # Minimum document frequency
    max_df=0.95,          # Maximum document frequency
    token_pattern=r'\b\w+\b'  # Token pattern
)
# Initialize BERTopic model
topic_model = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=vectorizer_model,
    calculate_probabilities=True,  # Enable probability calculation
    nr_topics=“auto”,             # Automatic topic detection
    verbose=True                  # Progress output
)
# Fit the model and transform documents
topics, probs = topic_model.fit_transform(documents)
# Save the model for future use
topic_model.save(“bertopic_model_turkish_cs”)
# Get topic information
topic_info = topic_model.get_topic_info()
print(f”Number of topics identified: {len(topic_info) - 1}”)
print(f”Outlier rate: {(topics == -1).sum() / len(topics) * 100:.1f}%”)