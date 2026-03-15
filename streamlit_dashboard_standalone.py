import streamlit as st
import pandas as pd
import numpy as np
import joblib
import textstat
import plotly.express as px

# Page config
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="🔮",
    layout="wide"
)

# Load models
@st.cache_resource
def load_models():
    try:
        model = joblib.load('models/sentiment_model_latest.pkl')
        tfidf = joblib.load('models/tfidf_latest.pkl')
        encoder = joblib.load('models/encoder_latest.pkl')
        scaler = joblib.load('models/scaler_latest.pkl')
        metadata = joblib.load('models/metadata_latest.pkl')
        return model, tfidf, encoder, scaler, metadata
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, None

model, tfidf, encoder, scaler, metadata = load_models()

# Feature extraction
def extract_features(text):
    return {
        'char_count': len(str(text)),
        'word_count': len(str(text).split()),
        'avg_word_length': np.mean([len(word) for word in str(text).split()] or [0]),
        'flesch_reading_ease': textstat.flesch_reading_ease(str(text)),
        'flesch_kincaid_grade': textstat.flesch_kincaid_grade(str(text)),
    }

# Prediction function
def predict_sentiment(text):
    if not all([model, tfidf, encoder, scaler]):
        return None
    
    # Extract features
    tfidf_features = tfidf.transform([text]).toarray()
    custom_dict = extract_features(text)
    custom_features = np.array(list(custom_dict.values())).reshape(1, -1)
    X = np.hstack([tfidf_features, custom_features])
    
    # Scale if needed
    if metadata.get('needs_scaling', False):
        X = scaler.transform(X)
    
    # Predict
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    sentiment = encoder.inverse_transform([prediction])[0]
    
    return {
        'sentiment': sentiment,
        'confidence': float(max(probabilities)),
        'probabilities': {
            class_name: float(prob) 
            for class_name, prob in zip(encoder.classes_, probabilities)
        }
    }

# Title
st.title("🔮 Cybersecurity Sentiment Analysis Dashboard")
st.markdown("---")

# Sidebar
st.sidebar.header("📋 Navigation")
mode = st.sidebar.radio("Select Mode:", ["Single Prediction", "Batch Analysis", "Model Info"])

# Check if models loaded
if not all([model, tfidf, encoder, scaler]):
    st.error("⚠️ Models not loaded. Please ensure model files are in the 'models/' directory.")
    st.stop()

# SINGLE PREDICTION
if mode == "Single Prediction":
    st.header("🔮 Single Text Prediction")
    
    text_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste cybersecurity-related text here..."
    )
    
    if st.button("🔍 Analyze Sentiment", type="primary"):
        if text_input.strip():
            with st.spinner("Analyzing..."):
                result = predict_sentiment(text_input)
                
                if result:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Sentiment", result['sentiment'])
                    with col2:
                        st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                    
                    # Probabilities
                    st.subheader("Probability Distribution")
                    prob_df = pd.DataFrame.from_dict(
                        result['probabilities'],
                        orient='index',
                        columns=['Probability']
                    )
                    fig = px.bar(prob_df, y='Probability', color=prob_df.index)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Please enter some text to analyze")

# BATCH ANALYSIS
elif mode == "Batch Analysis":
    st.header("📦 Batch Analysis")
    
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {len(df)} rows")
        st.dataframe(df.head())
        
        text_column = st.selectbox("Select text column:", df.columns)
        
        if st.button("🚀 Analyze Batch", type="primary"):
            texts = df[text_column].astype(str).tolist()
            
            progress_bar = st.progress(0)
            results = []
            
            for i, text in enumerate(texts):
                result = predict_sentiment(text)
                if result:
                    results.append({
                        'text': text,
                        'sentiment': result['sentiment'],
                        'confidence': result['confidence']
                    })
                progress_bar.progress((i + 1) / len(texts))
            
            results_df = pd.DataFrame(results)
            
            st.success(f"✓ Analyzed {len(results_df)} texts")
            
            # Distribution
            st.subheader("Sentiment Distribution")
            
            col1, col2 = st.columns(2)
            
            with col1:
                sentiment_counts = results_df['sentiment'].value_counts()
                fig = px.pie(
                    values=sentiment_counts.values,
                    names=sentiment_counts.index,
                    title="Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("Summary Statistics")
                total = len(results_df)
                for sentiment in encoder.classes_:
                    count = len(results_df[results_df['sentiment'] == sentiment])
                    percentage = (count / total) * 100
                    st.metric(
                        sentiment.capitalize(),
                        f"{count}",
                        f"{percentage:.1f}%"
                    )
            
            # Results table
            st.subheader("Detailed Results")
            st.dataframe(results_df)
            
            # Download
            csv = results_df.to_csv(index=False)
            st.download_button(
                "⬇️ Download Results",
                csv,
                "sentiment_results.csv",
                "text/csv"
            )

# MODEL INFO
elif mode == "Model Info":
    st.header("ℹ️ Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Model Type", metadata['model_type'])
        st.metric("Accuracy", f"{metadata['accuracy']*100:.2f}%")
    
    with col2:
        st.metric("Classes", len(metadata['classes']))
        st.metric("Features", metadata['n_features'])
    
    st.subheader("Sentiment Classes")
    st.write(", ".join(metadata['classes']))
    
    st.subheader("Model Details")
    st.json(metadata)