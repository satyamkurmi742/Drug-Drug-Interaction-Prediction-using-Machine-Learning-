# Drug-Drug Interaction (DDI) Prediction using Machine Learning

## 📌 Project Overview
This project predicts **Drug-Drug Interactions (DDIs)** using **Machine Learning**.  
DDIs are critical in pharmacology as they can cause **adverse effects** when two or more drugs are taken together.  

We use **drug pair embeddings** and classification models (**XGBoost**) to predict the type of interaction between drugs.

---

## 📂 Dataset
- **Source:** [Mendeley: DrugBank-Extracted DDI dataset](https://data.mendeley.com/)  
- **Preprocessed & label-encoded version used**

**Key Columns:**
- `drug1_name` → Name of the first drug  
- `drug2_name` → Name of the second drug  
- `drug1id_num`, `drug2id_num` → Numeric IDs for drugs  
- `merged DDI type index` → Target variable (interaction type, multi-class classification)  

---

## ⚙️ Approach

### 1. Exploratory Data Analysis (EDA)
- Distribution of interaction types  
- Most frequent drugs in interactions  
- Network graph of drugs & their interaction types  
- Outlier checks  

### 2. Preprocessing
- Label Encoding for drugs & interaction types  
- Word2Vec embeddings trained on drug sequences → each drug represented as a dense vector  
- Final feature representation = concatenation of drug1 & drug2 embeddings  

### 3. Model Training
- Models tried: **XGBoost (best performing)**  
- GroupKFold to prevent drug pair leakage across splits  
- Hyperparameter tuning with **Optuna**  

### 4. Hyperparameter Tuning (Optuna)
**Parameters tuned:**  
`max_depth`, `learning_rate`, `subsample`, `colsample_bytree`,  
`min_child_weight`, `reg_lambda`, `reg_alpha`  

- Early stopping applied to avoid overfitting  

---

## 📊 Results

| Model        | Accuracy |
|--------------|----------|
| XGBoost (tuned) | **86.05%** |

- **Training Accuracy:** ~99%  
- **Validation Accuracy:** ~86%  
- Good generalization with tuned parameters ✅  

---

## 🛠 Tech Stack
- **Python** → pandas, numpy, matplotlib, seaborn  
- **scikit-learn** → Random Forest, preprocessing  
- **XGBoost** → classification  
- **Optuna** → hyperparameter tuning  
- **FastAPI** → deployment  
- **gensim** → Word2Vec embeddings  

---

## 🚀 How to Run
```bash
# Clone the repo
git clone https://github.com/your-username/ddi-prediction.git
cd ddi-prediction

# Install dependencies
pip install -r requirements.txt

# Run training
python train.py

# Start FastAPI server
uvicorn app:app --reload
```

---

## 📌 Future Work
- Try **Graph Neural Networks (GNNs)** for better drug relation modeling  
- Add **explainability** (SHAP values) to interpret predictions  
- Extend dataset with real-world clinical data  

---

## 📜 License
MIT License © 2025
