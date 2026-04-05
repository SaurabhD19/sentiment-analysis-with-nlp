# Airline Sentiment Analysis

## Project Overview
This project performs sentiment analysis on airline customer tweets to classify them as complaints (negative) or non-complaints (positive/neutral). It compares traditional machine learning (Naive Bayes with TF-IDF) against modern deep learning (BERT fine-tuning).

## Dataset
- **Source**: Twitter data related to major US airlines
- **Training**: 3,400 labeled tweets (balanced: 1,700 complaints, 1,700 non-complaints)
- **Test**: Unlabeled tweets for prediction
- **Features**: Tweet text, airline mentioned

## Methodology
1. **Data Preprocessing**: Text cleaning, tokenization, stopword removal
2. **Traditional ML**: TF-IDF vectorization + Naive Bayes classification
3. **Deep Learning**: BERT model fine-tuning for sequence classification
4. **Evaluation**: AUC, accuracy, ROC curves
5. **Prediction**: Apply best model to test data

## Results
- BERT achieves ~92% validation accuracy vs ~80% for Naive Bayes
- Successfully identifies positive customer feedback from social media

## Technologies Used
- Python, PyTorch, Transformers, scikit-learn, NLTK, pandas, matplotlib

## Setup Instructions
1. Clone the repository
2. Create virtual environment: `python -m venv .venv`
3. Activate: `source .venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Run the notebook: `jupyter notebook Sentiment-analysis.ipynb`

## Usage
- Open and run `Sentiment-analysis.ipynb` for full analysis



### Project Summary
- **Dataset**: 3,400 labeled tweets (complaints vs non-complaints)
- **Models Compared**: Naive Bayes (AUC ~0.85) vs BERT (AUC ~0.95)
- **BERT Performance**: ~92% validation accuracy
- **Key Skills**: NLP preprocessing, ML pipelines, deep learning with transformers, model evaluation
- **Technologies**: Python, PyTorch, Hugging Face Transformers, scikit-learn, NLTK