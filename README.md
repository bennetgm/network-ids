# Network Intrusion Detection System (IDS) with Machine Learning

This project implements an Intrusion Detection System using the NSL-KDD dataset and machine learning.  
It preprocesses the data, trains a Random Forest classifier, and evaluates its performance.  
It also includes a script to simulate "live" packet-by-packet detection.

---

## Features
- Data preprocessing (categorical encoding, label binarization, feature selection)
- Model training with Random Forest
- Evaluation using accuracy, precision, recall, F1-score
- Live stream simulation of network traffic classification

---

## Project Structure
```
network-ids/
│
├── src/
│   ├── data_prep.py         # Preprocessing pipeline
│   ├── model.py             # Train & save model
│   ├── live_detection.py    # Simulated real-time detection
│   └── evaluate.py          # Evaluation metrics & confusion matrix
│
└── data/
    ├── KDDTrain+.txt        # Training data (not in repo - link below)
    └── KDDTest+.txt         # Test data (not in repo - link below)
```

---

## Installation
```bash
git clone https://github.com/YOUR_USERNAME/network-ids.git
cd network-ids/src
pip install -r requirements.txt
```

Dependencies:
```
pandas
scikit-learn
numpy
joblib
```

---

## Usage
1. **Train the model**  
   ```bash
   python3 model.py
   ```

2. **Evaluate the model**  
   ```bash
   python3 evaluate.py
   ```

3. **Simulate live detection**  
   ```bash
   python3 live_detection.py
   ```

---

## Results
**Classification Report:**
```
              precision    recall  f1-score   support

           0       0.66      0.97      0.79      9711
           1       0.97      0.63      0.76     12833

    accuracy                           0.78     22544
   macro avg       0.82      0.80      0.77     22544
weighted avg       0.84      0.78      0.77     22544
```

**Confusion Matrix:**
```
[[9439  272]
 [4792 8041]]
```

---

## Dataset
The NSL-KDD dataset is available here:  
[https://www.kaggle.com/datasets/hassan06/nslkdd](https://www.kaggle.com/datasets/hassan06/nslkdd)

⚠️ **Note:** Dataset files (`KDDTrain+.txt`, `KDDTest+.txt`) are not included in this repo. Please download them manually and place them in the `data/` folder.

---

## Future Improvements
- Experiment with different algorithms (Logistic Regression, XGBoost, Neural Networks)
- Tune hyperparameters to improve recall on attack detection
- Add visualizations (confusion matrix heatmap, ROC curve)
