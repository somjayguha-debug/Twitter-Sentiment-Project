import pandas as pd
import numpy as np
import tensorflow as tf
import re
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from joblib import dump

# ---------------------------
# Config
# ---------------------------
VOCAB_SIZE = 5000
MAX_LEN = 100
EMBED_DIM = 100

# ---------------------------
# Load data
# ---------------------------
data = pd.read_csv('Twitter_Data.csv')
TEXT_COL = "text"
# Clean text
def clean_text(text):
    text = str(text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.lower()

data[TEXT_COL] = data[TEXT_COL].apply(clean_text)



# Labels
data['sentiment'] = data['sentiment'].replace({
    'negative': 0,
    'neutral': 1,
    'positive': 2
})

X = data[TEXT_COL]
y = data['sentiment']

# ---------------------------
# Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# Tokenization
# ---------------------------
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding='post')

# ---------------------------
# Label encoding
# ---------------------------
label_encoder = LabelEncoder()
y_train_enc = label_encoder.fit_transform(y_train)
y_test_enc = label_encoder.transform(y_test)

y_train_oh = tf.keras.utils.to_categorical(y_train_enc, num_classes=3)
y_test_oh = tf.keras.utils.to_categorical(y_test_enc, num_classes=3)

# ---------------------------
# Model
# ---------------------------
model = tf.keras.Sequential([
    Embedding(VOCAB_SIZE, EMBED_DIM, input_length=MAX_LEN),
    LSTM(128),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ---------------------------
# Train
# ---------------------------
history = model.fit(
    X_train_pad,
    y_train_oh,
    epochs=5,
    batch_size=32,
    validation_data=(X_test_pad, y_test_oh)
)

# ---------------------------
# Save artifacts (IMPORTANT)
# ---------------------------
model.save("sentiment_model.keras")   # ✅ NEW FORMAT
dump(tokenizer, "tokenizer.joblib")
dump(label_encoder, "label_encoder.joblib")

print("✅ Model + tokenizer + encoder saved successfully!")