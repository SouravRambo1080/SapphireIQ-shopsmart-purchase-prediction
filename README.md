# ShopSmart E-Commerce Customer Purchase Prediction (Logistic Regression)

Supervised binary classification project for **Sapphire IQ** predicting whether a customer completes a purchase (`Purchase`: `0` = No Purchase, `1` = Purchase) from **10,000** customer session and profile records.

## Key Results (80/20 Stratified Test Split)
- **Accuracy:** `0.6920`
- **Precision:** `0.7063`
- **Recall:** `0.8981`
- **F1-Score:** `0.7908`
- **ROC-AUC:** `0.7072`
- **Confusion Matrix:** `TN = 220`, `FP = 484`, `FN = 132`, `TP = 1,164`

## Objectives Covered
1. **EDA & Data Audit:** Target balance (`6,480` purchases / `3,520` non-purchases), `0` duplicates, missingness across 10 columns, and segment conversion drivers.
2. **Preprocessing Pipeline:** Leakage-safe `ColumnTransformer` with median imputation + `StandardScaler` for numeric features and most-frequent imputation + `OneHotEncoder` for categoricals.
3. **Model Development:** Logistic Regression trained on a stratified 80/20 split (`Customer_ID` excluded).
4. **Evaluation & Interactive Dashboard:** Classification metrics, Confusion Matrix, ROC curve, `predict_new_customers()` helper, and an `ipywidgets` probability-threshold dashboard.

## Visuals
![Segment Conversion](assets/shopsmart_segment_conversion.png)
![Logistic Regression Evaluation](assets/shopsmart_lr_evaluation.png)

## Quick Start
```bash
pip install -r requirements.txt
jupyter notebook ShopSmart_Customer_Purchase_Prediction_Dashboard.ipynb