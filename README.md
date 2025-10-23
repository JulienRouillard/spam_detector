# AT&T Spam Detector 🕵️‍♀️

An automated SMS spam detection system built using Deep Learning techniques, designed to protect AT&T users from unsolicited spam messages.

## 🎯 Objectives

- Develop an automated spam detection system capable of real-time classification
- Achieve high accuracy while minimizing false positives to preserve user experience
- Compare different deep learning approaches to identify the optimal solution

## 📊 Dataset

The project utilizes the SMS Spam Collection dataset containing 5,572 labeled messages:
- **Legitimate messages (ham)**: 4,825 (86.6%)
- **Spam messages**: 747 (13.4%)

## 📈 Results and Performance

### Model Comparison

| Metric | Custom 1 | Custom 2 | BERT | Best Model |
|--------|-----------------|--------------------------|------|------------|
| **Accuracy** | 98.74% | 99.01% | **99.19%** | 🏆 BERT |
| **Precision** | 96.55% | **98.59%** | 95.97% | 🏆 Custom 2 |
| **Recall** | 93.96% | 93.96% | **97.95%** | 🏆 BERT |
| **F1-Score** | 95.24% | 96.22% | **96.95%** | 🏆 BERT |
| **Legitimate Classification Rate** | 99.48% | **99.79%** | 99.69% | 🏆 Custom 2 |

### Key Findings

- **BERT** achieves the highest overall performance with superior accuracy, recall, and F1-score
- **Custom Model 2** demonstrates exceptional precision (98.59%) and minimizes false positives, making it ideal for user experience prioritization
- **BERT's recall** (97.95%) indicates superior spam detection capabilities
- All three models maintain accuracy above 98%, validating the effectiveness of the deep learning approach

### Trade-offs

- **Custom Model 2**: Fewer false positives (better user experience) but slightly lower spam detection rate
- **BERT**: Higher spam detection rate (better security) but more false positives
- **Recommendation**: Deploy Custom Model 2 when user experience is paramount; otherwise, BERT provides the optimal balance

## ⚠️ Limitations and Future Improvements

### Current Limitations

- **Dataset Size**: Limited to 5,572 messages; additional training data would improve generalization
- **Language Support**: Models trained exclusively on English messages; multilingual support requires retraining
- **Spam Evolution**: Spam techniques evolve rapidly; periodic retraining with new examples is necessary
- **Class Imbalance**: 13.4% spam representation may limit model's ability to detect novel spam patterns

### Proposed Enhancements

- **Data Augmentation**: Expand dataset with additional spam examples to balance class distribution
- **Imbalance Handling**: Implement techniques such as SMOTE
- **Inference Optimization**: Evaluate DistilBERT model for reduced latency

## 🛠️ Technical Stack

- **Framework**: PyTorch
- **NLP**: Transformers (Hugging Face), BERT
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Evaluation**: Scikit-learn

## 📁 Project Structure

```
spam_detector/
│
├── spam_detector.ipynb          # Main notebook with full pipeline
├── spam.csv                     # Dataset
├── requirements.txt             # Python dependencies
│
├── bert_model/                  # BERT model artifacts
│   ├── bert_spam_detector.pt    # Trained BERT model
│   └── bert_performance.json    # Performance metrics
│
├── custom_model/                # Custom models
│   ├── custom_spam_detector.pt  # Custom Model 1
│   ├── custom_spam_detector_2.pt # Custom Model 2 (enhanced)
│   ├── history_custom.json      # Training history Model 1
│   └── history_custom_2.json    # Training history Model 2
│
└── gridsearch/                  # Hyperparameter tuning results
    ├── spam_detector_*.pt       # Model checkpoints
    └── history_custom_*.json    # Training histories
```

## 📦 Model Files

Due to GitHub's file size limitations, the trained BERT model file (`bert_spam_detector.pt` - 417 MB) is not included in this repository.

**What's included:**
- ✅ Custom LSTM models (Custom 1 & 2)
- ✅ Grid search results and hyperparameter tuning checkpoints
- ✅ All training histories and performance metrics (JSON files)

## 🚀 Installation and Usage

### Setup

1. Clone the repository:
```bash
git clone https://github.com/JulienRouillard/spam_detector.git
cd spam_detector
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Launch the Jupyter notebook:
```bash
jupyter notebook spam_detector.ipynb
```

### Running the Models

The notebook is structured in sequential sections:
1. Data loading and exploratory analysis
2. Data preprocessing and tokenization
3. Custom LSTM models training and evaluation
4. BERT model fine-tuning and evaluation
5. Comparative performance analysis
6. Model testing on new messages

## 📧 Contact

**Julien Rouillard**  
Email: julien.rouillard@yahoo.fr  