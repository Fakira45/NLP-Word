# Import necessary libraries
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
from collections import Counter
import pandas as pd
import os

# -----------------------------
# Step 1: Read text data
# -----------------------------
# Set working directory (optional)
os.chdir(r"D:\Data Science ML\ML CODE")

# Read CSV file (make sure the file exists in this path)
df = pd.read_csv("model_evaluation_results.csv")

# Combine all text data from the CSV (convert everything to string just in case)
text = " ".join(df.astype(str).values.flatten())

# -----------------------------
# Step 2: Customize Stopwords
# -----------------------------
stopwords = set(STOPWORDS)
stopwords.update(["machine", "learning", "data", "use", "system", "model", "accuracy", "score"])  # remove common words

# -----------------------------
# Step 3: Generate Word Cloud
# -----------------------------
wordcloud = WordCloud(
    width=1000,
    height=600,
    background_color='white',
    stopwords=stopwords,
    colormap='plasma',  # color theme
    contour_color='steelblue',
    contour_width=2
).generate(text)

# -----------------------------
# Step 4: Display the Word Cloud
# -----------------------------
plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation='quadric')
plt.axis("off")
plt.margins(x=0, y=0)
plt.title("Word Cloud from CSV Data", fontsize=18)
plt.show()

# -----------------------------
# Step 5: Show Most Common Words
# -----------------------------
words = text.split()
word_freq = Counter(words)
common_words = word_freq.most_common(10)

print("\nTop 10 Most Common Words:")
for word, freq in common_words:
    print(f"{word:<15} → {freq} times")

# -----------------------------
# Step 6: Save the Word Cloud
# -----------------------------
wordcloud.to_file("wordcloud_output.png")
print("\n✅ WordCloud image saved as 'wordcloud_output.png'")
