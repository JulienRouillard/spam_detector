# SMS Spam Detection: Comparing Deep Learning Approaches

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)
![NLP](https://img.shields.io/badge/NLP-BERT%20%7C%20LSTM-green)

**5,572 SMS messages. 747 spam. Can a custom neural network compete with BERT?**

This project compares three deep learning approaches to SMS spam detection: a custom LSTM architecture built from scratch, an optimized version with hyperparameter tuning, and a BERT-based transfer learning model. The goal is to find the best balance between accuracy, precision, and recall while understanding the trade-offs each architecture offers.

---

## 🎯 Core Challenge

SMS spam filters must solve a difficult problem: detect as many spam messages as possible (high recall) without accidentally blocking legitimate messages (high precision). With a heavily imbalanced dataset (87% legitimate, 13% spam), building a robust classifier requires careful architecture choices and training strategies.

**Key Question:** Can a custom LSTM model match or beat BERT's performance? What are the trade-offs?

---

## 📊 Three Models Compared

### Model 1: Custom LSTM (Baseline)

I built a custom LSTM-based classifier from scratch to establish a baseline:

**Architecture:**
- Embedding layer (vocab_size → 128 dimensions)
- LSTM layer (128 → 64 hidden units)
- Fully connected output layer
- Binary Cross-Entropy loss

**Results:**
- **Accuracy:** 98.74%
- **Precision:** 96.55%
- **Recall:** 93.96%
- **F1-Score:** 95.24%

**Key Insight:** A simple custom LSTM achieves strong baseline performance: 99.48% of legitimate messages are correctly identified, while 93.96% of spam is detected. The model works well but leaves room for improvement in spam detection.

---

### Model 2: Optimized LSTM (Grid Search)

I improved the baseline by adding regularization techniques and running a manual grid search over 24 hyperparameter combinations:

**Tested Parameters:**
- Embedding dimensions: [32, 64, 128]
- Dropout rates: [0.5, 0.6, 0.7, 0.8]
- Weight decay (L2): [1e-4, 1e-5]

**Improvements & Best Configuration:**
- Added dropout layer (0.7) to prevent overfitting
- L2 regularization via weight decay (0.0001)
- BCEWithLogitsLoss for better numerical stability
- Embedding dimension: 64 (reduced from 128 to prevent overfitting)
- Learning rate scheduler reduces LR when validation loss stops improving

**Results:**
- **Accuracy:** 99.01% (+0.27 vs baseline)
- **Precision:** 98.59% (+2.04 vs baseline)
- **Recall:** 93.96% (same as baseline)
- **F1-Score:** 96.22% (+0.98 vs baseline)

**Key Insight:** Hyperparameter tuning significantly improved precision, reducing false positives from 5 to 2 per 966 legitimate messages (99.79% correct classification). However, recall remained unchanged, meaning spam detection rate didn't improve.

---

### Model 3: BERT Fine-Tuning (Transfer Learning)

I fine-tuned BERT-base-uncased to compare a state-of-the-art pre-trained model against custom architectures:

**Architecture:**
- BERT-base-uncased (110M parameters)
- Dropout layer (0.3)
- Classification head (768 → 2 classes)
- AdamW optimizer (lr=2e-5)
- 1 epoch training

**Results:**
- **Accuracy:** 99.19% (+0.18 vs Custom 2)
- **Precision:** 97.98% (-0.61 vs Custom 2)
- **Recall:** 97.95% (+4.0 vs Custom 2)
- **F1-Score:** 97.93% (+1.71 vs Custom 2)

**Key Insight:** BERT excels at detecting spam (97.95% recall, +4.0 vs Custom 2) while maintaining strong precision (97.98%, only -0.61% vs Custom 2). The trade-off is minimal: BERT catches significantly more spam with only slightly more false positives (3 vs 2 per 966 legitimate messages).

---

## 🔬 Methodology

**Data Processing:**
- Loaded 5,572 SMS messages with heavy class imbalance (87% ham, 13% spam)
- Removed empty columns and encoded labels (ham=0, spam=1)
- Tokenized all messages using BERT tokenizer (bert-base-uncased)
- Applied truncation and padding to max_length=64 tokens
- Split: 80% training (4,458 messages) / 20% validation (1,114 messages) with stratification

**Evaluation Strategy:**
- Tracked accuracy, precision, recall, and F1-score on validation set
- Analyzed confusion matrices to understand false positive vs false negative trade-offs
- Examined individual error cases to understand model limitations

---

## 🛠️ Tech Stack

**Deep Learning:**
- `torch` — Neural network architecture and training
- `transformers` (Hugging Face) — BERT tokenizer and pre-trained models
- `torch.nn` — LSTM, Dropout, Linear layers
- `torch.optim` — Adam, AdamW optimizers with learning rate scheduling

**Data Processing:**
- `pandas` — Data loading and manipulation
- `sklearn.model_selection` — Train/test split with stratification

**Visualization & Evaluation:**
- `matplotlib`, `seaborn` — Confusion matrices
- `plotly` — Training curves (loss, accuracy)
- `sklearn.metrics` — Accuracy, precision, recall, F1-score

---

## 💡 Business Applications

**Recommended: BERT for Production**
- Best overall performance with 99.19% accuracy and 97.95% recall
- Minimal precision trade-off (-0.61% vs Custom 2) for significantly better spam detection (+4.0%)
- Only 1 additional false positive per 966 legitimate messages compared to Custom 2
- Ideal for most use cases where catching spam is important

**Alternative: Custom Model 2 for Extreme UX Priority**
- Use only when absolutely minimizing false positives is the top priority
- 98.59% precision means only 2 legitimate messages blocked per 966
- Trade-off: misses 6 more spam messages per 149 compared to BERT

---

## 📁 Project Structure

```
spam_detector/
│
├── spam_detector.ipynb          # Complete analysis workflow
├── spam.csv                     # Dataset (5,572 SMS messages)
├── requirements.txt             # Python dependencies
│
├── bert_model/
│   ├── bert_spam_detector.pt    # BERT fine-tuned weights (417MB - not on GitHub)
│   └── bert_performance.json    # Training metrics
│
├── custom_model/
│   ├── custom_spam_detector.pt  # Custom LSTM baseline
│   ├── custom_spam_detector_2.pt # Optimized LSTM
│   ├── history_custom.json      # Baseline training history
│   └── history_custom_2.json    # Optimized training history
│
└── gridsearch/
    ├── custom_spam_detector_*.pt # 24 hyperparameter checkpoints
    └── history_custom_*.json     # Grid search training histories
```

**Note:** BERT model file (417MB) is excluded from GitHub due to size limits. All training code is available in the notebook to reproduce results.

---

## 🚀 Installation

### Setup

```bash
git clone https://github.com/JulienRouillard/spam_detector.git
cd spam_detector
pip install -r requirements.txt
jupyter notebook spam_detector.ipynb
```

---

## 📈 Key Results Summary

| Metric | Custom 1 | Custom 2 | BERT | Best |
|--------|----------|----------|------|------|
| **Accuracy** | 98.74% | 99.01% | **99.19%** | 🏆 BERT |
| **Precision** | 96.55% | **98.59%** | 97.98% | 🏆 Custom 2 |
| **Recall** | 93.96% | 93.96% | **97.95%** | 🏆 BERT |
| **F1-Score** | 95.24% | 96.22% | **97.93%** | 🏆 BERT |
| **False Positives** | 5/966 | **2/966** | 3/966 | 🏆 Custom 2 |

**Key Finding:** BERT provides the best overall performance with significantly better spam detection (+4.0% recall) while losing only 0.61% in precision compared to Custom 2. The trade-off is minimal: one additional false positive per 966 legitimate messages in exchange for detecting 6 more spam messages per 149.

---

## 📬 Contact

**Julien Rouillard**  
📧 julien.rouillard@yahoo.fr  
🔗 [GitHub](https://github.com/JulienRouillard) | [LinkedIn](https://www.linkedin.com/in/julien-rouillard-a738a33a9/)