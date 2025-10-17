import streamlit as st

# MUST be the first Streamlit command
st.set_page_config(page_title="Fake News Detection", layout="wide")

# Standard imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
import textstat
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ---------------------------------------------------------
# NLTK: Download and FORCE-LOAD corpora to avoid lazy-loader bugs
# ---------------------------------------------------------
@st.cache_resource
def download_and_load_nltk():
    # Download
    for corpus in ['stopwords', 'wordnet', 'omw-1.4', 'cmudict']:
        try:
            nltk.data.find(f'corpora/{corpus}')
        except LookupError:
            nltk.download(corpus, quiet=True)
    # Force initialization
    _ = stopwords.words('english')
    _ = wordnet.synsets('good')
    _ = WordNetLemmatizer().lemmatize('running', pos='v')

download_and_load_nltk()

# ---------------------------------------------------------
# Safe readability function
# ---------------------------------------------------------
def safe_flesch(text):
    try:
        return textstat.flesch_reading_ease(str(text))
    except Exception:
        return np.nan

# ---------------------------------------------------------
# Custom transformer
# ---------------------------------------------------------
class ColumnExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, column):
        self.column = column
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        if isinstance(self.column, list):
            return X[self.column]
        return X[[self.column]]

# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
@st.cache_data
def load_data():
    try:
        fake_df = pd.read_csv('Fake.csv')
        true_df = pd.read_csv('True.csv')
    except FileNotFoundError:
        st.error("❌ Please place 'Fake.csv' and 'True.csv' in the same folder as this script.")
        st.stop()
    fake_df['label'] = 0
    true_df['label'] = 1
    df = pd.concat([fake_df, true_df], ignore_index=True)
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.dropna().reset_index(drop=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

# ---------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\d+', '', text)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = text.split()
    clean_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(clean_tokens)

# ---------------------------------------------------------
# Main app
# ---------------------------------------------------------
def main():
    st.title("🔍 Fake News Detection: Model Comparison")
    st.markdown("Compare **Logistic Regression**, **Naive Bayes**, **Random Forest**, and **LSTM** for fake news classification.")

    # Load data
    df = load_data()
    st.write(f"✅ Data loaded. Shape: {df.shape}")
    st.dataframe(df.head())

    # Feature engineering
    df['text_length'] = df['text'].apply(len)
    df['flesch_reading_ease'] = df['text'].apply(safe_flesch)
    df['flesch_reading_ease'].fillna(df['flesch_reading_ease'].mean(), inplace=True)
    df['exclamation_count'] = df['text'].apply(lambda x: x.count('!'))
    df['question_mark_count'] = df['text'].apply(lambda x: x.count('?'))
    df['capital_letters_count'] = df['text'].apply(lambda x: sum(1 for c in x if c.isupper()))
    df['capital_letters_ratio'] = df['text'].apply(lambda x: sum(1 for c in x if c.isupper()) / len(x) if len(x) > 0 else 0)

    df['clean_text'] = df['text'].apply(preprocess_text)
    df['cleaned_text_length'] = df['clean_text'].apply(len)

    # Class distribution
    st.subheader("📊 Class Distribution (After Cleaning)")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=df, x='label', hue='label', palette=['red', 'green'], legend=False, ax=ax)
    total = len(df)
    for p in ax.patches:
        ax.annotate(f'{p.get_height()} ({p.get_height() / total * 100:.1f}%)',
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', fontsize=11, color='black', xytext=(0, 5),
                    textcoords='offset points')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Fake News', 'True News'])
    ax.set_title('Fake (0) vs True (1) News')
    st.pyplot(fig)

    # Train-validation split
    tfidf = TfidfVectorizer(max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df['clean_text'])
    X_train, X_temp, y_train, y_temp = train_test_split(
        tfidf_matrix, df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    # Pipelines
    numerical_features = ['flesch_reading_ease', 'exclamation_count', 'question_mark_count',
                          'capital_letters_count', 'cleaned_text_length']
    text_features = 'clean_text'

    text_pipeline = Pipeline([
        ('selector', ColumnExtractor(text_features)),
        ('tfidf', TfidfVectorizer(max_features=5000))
    ])
    numerical_pipeline = Pipeline([
        ('selector', ColumnExtractor(numerical_features)),
        ('scaler', StandardScaler())
    ])
    combined_features = FeatureUnion([
        ('text', text_pipeline),
        ('num', numerical_pipeline)
    ])

    train_idx = y_train.index
    val_idx = y_val.index

    X_train_df = df.loc[train_idx, numerical_features + [text_features]]
    X_val_df = df.loc[val_idx, numerical_features + [text_features]]

    combined_features.fit(X_train_df)
    X_train_proc = combined_features.transform(X_train_df)
    X_val_proc = combined_features.transform(X_val_df)

    X_train_text = text_pipeline.fit_transform(X_train_df)
    X_val_text = text_pipeline.transform(X_val_df)

    # Train models
    st.subheader("⚙️ Training Models...")
    log_reg = LogisticRegression(max_iter=1000)
    nb = MultinomialNB()
    rf = RandomForestClassifier(n_estimators=100, random_state=42)

    log_reg.fit(X_train_proc, y_train)
    nb.fit(X_train_text, y_train)
    rf.fit(X_train_proc, y_train)

    # LSTM
    max_words = 10000
    maxlen = 100
    tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['clean_text'])
    sequences = tokenizer.texts_to_sequences(df['clean_text'])
    padded = pad_sequences(sequences, maxlen=maxlen, padding='post', truncating='post')

    X_train_lstm = padded[train_idx]
    X_val_lstm = padded[val_idx]

    lstm_model = Sequential([
        Embedding(max_words, 128, input_length=maxlen),
        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.3),
        Bidirectional(LSTM(32)),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    lstm_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5)

    with st.spinner("Training LSTM... (1–2 minutes)"):
        lstm_model.fit(
            X_train_lstm, y_train,
            epochs=10,
            batch_size=64,
            validation_data=(X_val_lstm, y_val),
            callbacks=[early_stop, reduce_lr],
            verbose=0
        )

    # Evaluate
    models = {
        'Logistic Regression': (log_reg, X_val_proc),
        'Naive Bayes': (nb, X_val_text),
        'Random Forest': (rf, X_val_proc),
        'LSTM': (lstm_model, X_val_lstm)
    }

    results = {}
    for name, (model, X) in models.items():
        if name == 'LSTM':
            y_prob = model.predict(X)
            y_pred = (y_prob > 0.5).astype("int32").flatten()
        else:
            y_pred = model.predict(X)
        cm = confusion_matrix(y_val, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_val, y_pred, average='binary')
        results[name] = {'F1-score': f1, 'Precision': prec, 'Recall': rec}

    results_df = pd.DataFrame(results).T[['Precision', 'Recall', 'F1-score']]
    st.subheader("📈 Validation Results")
    st.dataframe(results_df.style.format("{:.4f}"))

    # F1 comparison plot
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=results_df.index, y='F1-score', data=results_df, palette='rocket', ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title('F1-score Comparison (Validation Set)')
    st.pyplot(fig)

    # Conclusion
    best_model = results_df['F1-score'].idxmax()
    st.subheader("🏆 Conclusion")
    st.success(f"**{best_model}** achieved the highest F1-score on the validation set.")
    st.write("""
    - **LSTM** captures sequential patterns and typically outperforms traditional models.
    - **Logistic Regression** and **Random Forest** also perform strongly with engineered features.
    - **Naive Bayes** is fast but less accurate here.
    """)

if __name__ == "__main__":
    main()