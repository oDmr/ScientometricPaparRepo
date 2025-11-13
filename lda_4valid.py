from gensim.models import LdaModel
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel
import matplotlib.pyplot as plt
# Prepare documents for LDA
processed_docs = [doc.split() for doc in documents]
# Create dictionary and corpus
dictionary = Dictionary(processed_docs)
dictionary.filter_extremes(no_below=5, no_above=0.95)
corpus = [dictionary.doc2bow(doc) for doc in processed_docs]
# Grid search for optimal number of topics
coherence_scores = []
perplexity_scores = []
topic_nums = range(50, 126, 5)
for num_topics in topic_nums:
    print(f”Training LDA with {num_topics} topics...”)
    # Train LDA model
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=42,
        passes=10,              # Number of passes through corpus
        alpha='auto',           # Document-topic density
        eta='auto',            # Word-topic density
        per_word_topics=True,   # Compute per-word topics
        eval_every=10,         # Evaluate perplexity
        iterations=100,        # Max iterations per document
        chunksize=100          # Number of documents per batch
    )
    # Calculate coherence score
    coherence_model = CoherenceModel(
        model=lda_model,
        texts=processed_docs,
        dictionary=dictionary,
        coherence='c_v'
    )
    coherence_scores.append(coherence_model.get_coherence())
    perplexity_scores.append(lda_model.log_perplexity(corpus))
# Find optimal number of topics
optimal_topics = topic_nums[np.argmax(coherence_scores)]
print(f”Optimal number of topics: {optimal_topics}”)
print(f”Maximum coherence score: {max(coherence_scores):.4f}”)
# Train final model with optimal parameters
final_lda = LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=optimal_topics,
    random_state=42,
    passes=20,
    alpha='auto',
    beta='auto',
    per_word_topics=True
)
# Save model
final_lda.save(“lda_model_turkish_cs”)
