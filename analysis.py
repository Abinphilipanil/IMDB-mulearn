from wordcloud import WordCloud

# Word frequency
word_counts = Counter([word for review in X_train for word in review])
print("Most common tokens:", word_counts.most_common(10))

# WordCloud
all_words = [index_to_word.get(i, "?") for review in X_train[:5000] for i in review]
wc = WordCloud(width=800, height=400, background_color="white").generate(" ".join(all_words))

plt.figure(figsize=(12,6))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud of Frequent Words")
plt.show()