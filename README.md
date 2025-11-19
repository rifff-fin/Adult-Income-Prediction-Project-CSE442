# CSE442 - Adult Income Prediction Project
### Predicting whether income exceeds $50K/yr based on census data

**Course**: CSE442 - Introduction to Machine Learning  
**Dataset**: UCI Adult Income Dataset (Census 1994)  
**Goal**: Binary classification (`<=50K` vs `>50K`)

---

### Dataset
- **Source**: UCI Machine Learning Repository
- **Original name**: Adult Dataset (a.k.a. "Census Income")
- **Rows**: ~48,842 (with duplicates removed in some versions)
- **Features**: 14 (age, workclass, education, occupation, etc.)
- **Target**: `target` → `<=50K` or `>50K`
- Full dataset included: `adult_income_dataset.csv`

---

### Project Highlights
- Complete EDA with visualizations
- Smart feature engineering:
  - `net_capital = capital_gain - capital_loss`
  - Log-transformed capital features
  - Rare country grouping (`Other`)
  - Binary indicators for capital gain/loss
- Handling class imbalance using `class_weight='balanced'` and `pos_weight`
- Compared multiple models:
  - Logistic Regression
  - Neural Network (PyTorch)
  - K-Nearest Neighbors
  - Decision Tree
  - K-Means Clustering (unsupervised exploration)
- Preprocessing pipeline with `ColumnTransformer` + OneHot + Scaling

---

### Models Performance (on test set)
| Model                  | Accuracy | ROC-AUC | F1 (>50K) |
|------------------------|----------|---------|-----------|
| Logistic Regression    | ~85.8%   | ~0.92   | ~0.70     |
| Neural Network (200ep) | ~86.1%   | ~0.93   | ~0.71     |
| Decision Tree          | ~81.9%   | ~0.85   | ~0.64     |
| KNN (k=10)             | ~83.5%   | ~0.89   | ~0.65     |

---

### How to Run
1. Clone the repo
   ```bash
   git clone https://github.com/yourusername/CSE442-Adult-Income-Prediction.git