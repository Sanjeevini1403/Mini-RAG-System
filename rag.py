import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

folder = "knowledge_base"

documents = []
filenames = []

# Load all text files
for file in os.listdir(folder):
    if file.endswith(".txt"):
        with open(os.path.join(folder, file), "r", encoding="utf-8") as f:
            documents.append(f.read())
            filenames.append(file)

# Create TF-IDF vectors
vectorizer = TfidfVectorizer()

doc_vectors = vectorizer.fit_transform(documents)

# User query
query = input("Ask Question: ")

query_vector = vectorizer.transform([query])

# Similarity calculation
scores = cosine_similarity(query_vector, doc_vectors)[0]

best_index = scores.argmax()

print("\n============================")
print("User Question:")
print(query)

print("\nRetrieved Document:")
print(filenames[best_index])

print("\nSimilarity Score:")
print(scores[best_index])

print("\nFinal Answer:")
print(documents[best_index][:500])
print("\n============================")