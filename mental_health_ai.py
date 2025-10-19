# -----------------------------
# Mental Health AI Project (Improved)
# Using: Scikit-learn, TensorFlow, spaCy
# -----------------------------

# 1️⃣ Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import RandomOverSampler
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
import spacy
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

# -----------------------------
# 2️⃣ Load Dataset
# -----------------------------
data_path = r"C:\Users\sethT\OneDrive\Desktop\MentalHealthAI\data"

train_data = pd.read_csv(os.path.join(data_path, "train.txt"), sep=";", names=["text","label"])
val_data = pd.read_csv(os.path.join(data_path, "val.txt"), sep=";", names=["text","label"])
test_data = pd.read_csv(os.path.join(data_path, "test.txt"), sep=";", names=["text","label"])

# Drop missing values
train_data = train_data.dropna()
val_data = val_data.dropna()
test_data = test_data.dropna()

# Merge training + validation
train_full = pd.concat([train_data, val_data], ignore_index=True)

# Lowercase text for consistency
train_full['text'] = train_full['text'].str.lower()
test_data['text'] = test_data['text'].str.lower()

X_train = train_full['text']
y_train = train_full['label']
X_test = test_data['text']
y_test = test_data['label']

print("Dataset Loaded:")
print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print(train_full.head())

# -----------------------------
# 3️⃣ Classical ML with Scikit-learn
# -----------------------------
vectorizer = TfidfVectorizer(max_features=2000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Handle class imbalance with oversampling
ros = RandomOverSampler()
X_train_vec_res, y_train_res = ros.fit_resample(X_train_vec, y_train)

clf = LogisticRegression(max_iter=300, class_weight='balanced')
clf.fit(X_train_vec_res, y_train_res)

pred = clf.predict(X_test_vec)
print("\n--- Scikit-learn Results ---")
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# Confusion matrix visualization
cm = confusion_matrix(y_test, pred, labels=clf.classes_)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=clf.classes_, yticklabels=clf.classes_, cmap='Blues')
plt.title("Confusion Matrix - Logistic Regression")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.show()

# -----------------------------
# 4️⃣ Deep Learning with TensorFlow (Improved LSTM)
# -----------------------------
le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)
y_test_encoded = le.transform(y_test)

tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

maxlen = 150  # longer sequences
X_train_pad = pad_sequences(X_train_seq, maxlen=maxlen, padding='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=maxlen, padding='post')

# Build Bidirectional LSTM with Dropout
dl_model = Sequential([
    Embedding(5000, 128, input_length=maxlen),
    Bidirectional(LSTM(128)),
    Dropout(0.3),
    Dense(len(le.classes_), activation='softmax')
])

dl_model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train model
history = dl_model.fit(X_train_pad, y_train_encoded, epochs=8, batch_size=64, validation_split=0.1)

# Evaluate
loss, acc = dl_model.evaluate(X_test_pad, y_test_encoded)
print("\n--- TensorFlow Bidirectional LSTM Results ---")
print("Test Accuracy:", acc)

# Plot training history
plt.figure(figsize=(8,6))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title("LSTM Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# -----------------------------
# 5️⃣ NLP with spaCy
# -----------------------------
sample_text = "Talking to BetterHelp helped me manage anxiety and stress."
doc = nlp(sample_text)

print("\n--- spaCy Named Entities ---")
for ent in doc.ents:
    print(ent.text, "-", ent.label_)

# Improved sentiment analysis using keywords
keywords_positive = ["happy", "relieved", "calm", "good", "better", "relax"]
keywords_negative = ["anxious", "sad", "stress", "angry", "depressed", "worry"]

sentiment = "Positive" if any(k in sample_text.lower() for k in keywords_positive) else \
            "Negative" if any(k in sample_text.lower() for k in keywords_negative) else "Neutral"

print("Sentiment:", sentiment)
