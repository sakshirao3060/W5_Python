# 📧 Spam Message Classifier using NLP & Neural Networks

This project builds a **Spam Detection System** using Natural Language Processing (NLP) and a Neural Network classifier in Python. It classifies SMS messages into **spam** or **ham (not spam)**.

---

## 🎯 Objective

To design and train a machine learning model that can accurately classify SMS text messages as spam or not spam, using:
- Text preprocessing (NLP)
- Feature extraction (TF-IDF)
- Deep learning (Keras Sequential model)
- Visualization and evaluation metrics

---

## 🧠 Technologies & Libraries Used

- **Python 3.9**
- **Pandas**
- **NumPy**
- **Matplotlib & Seaborn** (for plots)
- **NLTK** (Natural Language Toolkit)
- **Scikit-learn** (for TF-IDF, model evaluation)
- **TensorFlow / Keras** (for model building)

---

## 📁 Dataset

The dataset is automatically fetched from:

https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv


It consists of two columns:
- `label`: "ham" (not spam) or "spam"
- `message`: the actual SMS content

---

## ⚙️ How It Works

1. **Text Preprocessing**:
   - Lowercasing
   - Removing punctuation, stopwords, and special characters
   - Tokenization and stemming

2. **Feature Extraction**:
   - TF-IDF Vectorizer is used to convert text into numerical features

3. **Model Building**:
   - A simple Keras Sequential model with:
     - Dense layers
     - ReLU activation
     - Sigmoid output (binary classification)

4. **Model Evaluation**:
   - Accuracy, precision, recall, F1-score
   - Confusion matrix
   - Training loss and accuracy plots

---

## 📊 Output

- **Training Accuracy & Loss Plot**
- **Confusion Matrix Heatmap**
- **Classification Report**
- Final model accuracy: **~98%**

---

## 🚀 How to Run

1. Install required libraries:
   ```bash
   pip install -r requirements.txt
python3 spam.py
