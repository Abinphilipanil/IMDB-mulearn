import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

sns.set(style="whitegrid")

# Summary
print("Train samples:", len(X_train))
print("Test samples:", len(X_test))
print("Train labels distribution:", np.bincount(y_train))

# Plot class balance
sns.countplot(x=y_train, palette="pastel")
plt.title("Class Distribution (0 = Negative, 1 = Positive)")
plt.show()

# Review length distribution
review_lengths = [len(x) for x in X_train]
plt.hist(review_lengths, bins=50, color="skyblue", edgecolor="black")
plt.title("Distribution of Review Lengths")
plt.xlabel("Tokens per review")
plt.ylabel("Frequency")
plt.show()

# Decode reviews
word_index = imdb.get_word_index()
index_to_word = {v+3: k for k,v in word_index.items()}
index_to_word[0], index_to_word[1], index_to_word[2] = "<PAD>", "<START>", "<UNK>"

def decode_review(seq):
    return " ".join([index_to_word.get(i, "?") for i in seq])

print("Example review:", decode_review(X_train[0])[:400])
print("Label:", y_train[0])
