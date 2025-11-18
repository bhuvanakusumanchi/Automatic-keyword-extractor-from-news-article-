from sklearn.feature_extraction.text import TfidfVectorizer

# ✅ Step 1: Read your file
file_path = "news_article.txt"  # make sure file is in same folder
try:
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()
    print("✅ File loaded successfully!")
except FileNotFoundError:
    print("❌ File not found! Check your file path.")
    text = ""

# ✅ Step 2: Extract keywords automatically
if text.strip():
    # Use built-in English stopwords
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform([text])

    # Get words and scores
    scores = zip(vectorizer.get_feature_names_out(), X.toarray()[0])
    sorted_words = sorted(scores, key=lambda x: x[1], reverse=True)

    # ✅ Step 3: Display top 10 keywords
    print("\n🔑 Top Keywords in the Article:\n")
    for word, score in sorted_words[:10]:
        print(f"{word:<15} → {score:.4f}")
else:
    print("⚠️ The file is empty or could not be read.")
