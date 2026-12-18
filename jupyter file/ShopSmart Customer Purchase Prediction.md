```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
```


```python
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams['axes.titlesize']=12
plt.rcParams['axes.titleweight']='bold'
```


```python
df=pd.read_csv('Ecommerce_Purchase_Prediction_DataSet.csv')
print(f'Shape: {df.shape[0]:,} rows x {df.shape[1]} columns')
```

    Shape: 10,000 rows x 19 columns
    


```python
print('Duplicate rows:', df.duplicated().sum())
```

    Duplicate rows: 0
    


```python
print('\nTarget distribution (Purchase):')
```

    
    Target distribution (Purchase):
    


```python
print(df['Purchase'].value_counts())
```

    Purchase
    1    6480
    0    3520
    Name: count, dtype: int64
    


```python
print((df['Purchase'].value_counts(normalize=True) * 100).round(2))
```

    Purchase
    1    64.8
    0    35.2
    Name: proportion, dtype: float64
    


```python
missing_tbl=pd.DataFrame({
    'Missing_Count': df.isna().sum(),
    'Missing_Pct': (df.isna().mean() * 100).round(2)
})
print('\nMissing values:\n', missing_tbl[missing_tbl['Missing_Count'] > 0])
```

    
    Missing values:
                            Missing_Count  Missing_Pct
    Age                              238         2.38
    Gender                           204         2.04
    Device_Type                      145         1.45
    Traffic_Source                   240         2.40
    Membership_Type                  209         2.09
    Payment_Method                   213         2.13
    Session_Duration_Min             224         2.24
    Cart_Value_INR                   325         3.25
    Discount_Percent                 211         2.11
    Days_Since_Last_Visit            180         1.80
    Customer_Rating                  325         3.25
    


```python
num_cols=df.select_dtypes(include=[np.number]).columns.tolist()
corr_target=df[num_cols].corr()['Purchase'].drop('Purchase').sort_values(ascending=False)
print('Numeric correlations with Purchase:\n', corr_target.round(4))
```

    Numeric correlations with Purchase:
     Cart_Items               0.2316
    Products_Viewed          0.1090
    Previous_Orders          0.0816
    Session_Duration_Min     0.0793
    Cart_Value_INR           0.0542
    Discount_Percent         0.0495
    Pages_Viewed             0.0417
    Customer_Rating          0.0366
    Email_Open_Rate          0.0317
    Age                     -0.0011
    Days_Since_Last_Visit   -0.0433
    Returns_Last_Year       -0.0468
    Name: Purchase, dtype: float64
    


```python
for col in ['Membership_Type', 'Traffic_Source', 'Device_Type']:
    tbl=(df.groupby(col)['Purchase'].agg(Count='count', Conv_Rate=lambda s: s.mean() * 100))
    print(f'\nConversion rate by {col}:\n', tbl.round(2))
```

    
    Conversion rate by Membership_Type:
                      Count  Conv_Rate
    Membership_Type                  
    New               4119      60.99
    Premium           1446      72.13
    Regular           4226      66.07
    
    Conversion rate by Traffic_Source:
                     Count  Conv_Rate
    Traffic_Source                  
    Email            1443      70.06
    Organic          2952      63.48
    Paid Ads         2414      65.12
    Referral          997      62.99
    Social Media     1954      63.51
    
    Conversion rate by Device_Type:
                  Count  Conv_Rate
    Device_Type                  
    Desktop       3023      66.66
    Mobile        6056      63.56
    Tablet         776      67.14
    


```python
fig, axes=plt.subplots(1, 2, figsize=(12, 4.5))
mem_conv=(df.groupby('Membership_Type')['Purchase'].mean() * 100).sort_values()
axes[0].barh(mem_conv.index, mem_conv.values, color='#1D4ED8')
axes[0].set_title('Purchase Conversion Rate by Membership Type (%)')
axes[0].set_xlabel('Conversion Rate (%)')
axes[0].set_xlim(0, 85)

src_conv=(df.groupby('Traffic_Source')['Purchase'].mean() * 100).sort_values()
axes[1].barh(src_conv.index, src_conv.values, color='#0F766E')
axes[1].set_title('Purchase Conversion Rate by Traffic Source (%)')
axes[1].set_xlabel('Conversion Rate (%)')
axes[1].set_xlim(0, 85)
plt.tight_layout()
plt.show()
```


    
![png](output_10_0.png)
    



```python
X=df.drop(columns=['Customer_ID', 'Purchase'])
y=df['Purchase']

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f'Train rows: {len(X_train):,} | Test rows: {len(X_test):,}')
```

    Train rows: 8,000 | Test rows: 2,000
    


```python
clf = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]
```


```python
print('Evaluation Metrics:')
for k, v in metrics.items():
    print(f'  {k:10s}: {v:.4f}')

print('\nClassification Report:\n', classification_report(y_test, y_pred, target_names=['No Purchase', 'Purchase']))
```

    Evaluation Metrics:
      Accuracy  : 0.6920
      Precision : 0.7063
      Recall    : 0.8981
      F1_Score  : 0.7908
      ROC_AUC   : 0.7072
    
    Classification Report:
                   precision    recall  f1-score   support
    
     No Purchase       0.62      0.31      0.42       704
        Purchase       0.71      0.90      0.79      1296
    
        accuracy                           0.69      2000
       macro avg       0.67      0.61      0.60      2000
    weighted avg       0.68      0.69      0.66      2000
    
    


```python
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['No Purchase (0)', 'Purchase (1)'],
            yticklabels=['No Purchase (0)', 'Purchase (1)'])
axes[0].set_title('Confusion Matrix (Test Set)')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color='#1D4ED8', lw=2, label=f'Logistic Regression (AUC = {metrics["ROC_AUC"]:.4f})')
axes[1].plot([0, 1], [0, 1], linestyle='--', color='#64748B', label='Random Baseline')
axes[1].set_title('ROC Curve')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].legend(loc='lower right')
plt.tight_layout()
plt.show()
```


    
![png](output_14_0.png)
    



```python
metrics = {
    'Accuracy': accuracy_score(y_test, y_pred),
    'Precision': precision_score(y_test, y_pred),
    'Recall': recall_score(y_test, y_pred),
    'F1_Score': f1_score(y_test, y_pred),
    'ROC_AUC': roc_auc_score(y_test, y_prob)
}

def predict_new_customers(records_df):
    probs = clf.predict_proba(records_df)[:, 1]
    preds = clf.predict(records_df)
    out = records_df.copy()
    out['Purchase_Probability'] = np.round(probs, 4)
    out['Predicted_Purchase'] = preds
    return out

sample_new = X_test.head(3)
display(predict_new_customers(sample_new))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Age</th>
      <th>Gender</th>
      <th>Device_Type</th>
      <th>Traffic_Source</th>
      <th>Membership_Type</th>
      <th>Payment_Method</th>
      <th>Session_Duration_Min</th>
      <th>Pages_Viewed</th>
      <th>Products_Viewed</th>
      <th>Cart_Items</th>
      <th>Cart_Value_INR</th>
      <th>Discount_Percent</th>
      <th>Previous_Orders</th>
      <th>Days_Since_Last_Visit</th>
      <th>Email_Open_Rate</th>
      <th>Customer_Rating</th>
      <th>Returns_Last_Year</th>
      <th>Purchase_Probability</th>
      <th>Predicted_Purchase</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>6880</th>
      <td>18.0</td>
      <td>Male</td>
      <td>Desktop</td>
      <td>Email</td>
      <td>Regular</td>
      <td>Credit Card</td>
      <td>3.78</td>
      <td>10.0</td>
      <td>3</td>
      <td>0</td>
      <td>1442.41</td>
      <td>18.24</td>
      <td>2</td>
      <td>0.36</td>
      <td>0.375</td>
      <td>4.62</td>
      <td>1</td>
      <td>0.5438</td>
      <td>1</td>
    </tr>
    <tr>
      <th>7090</th>
      <td>24.0</td>
      <td>Male</td>
      <td>Tablet</td>
      <td>Email</td>
      <td>New</td>
      <td>UPI</td>
      <td>18.79</td>
      <td>10.0</td>
      <td>3</td>
      <td>3</td>
      <td>3712.95</td>
      <td>14.05</td>
      <td>5</td>
      <td>2.27</td>
      <td>0.120</td>
      <td>3.86</td>
      <td>2</td>
      <td>0.8638</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1620</th>
      <td>40.0</td>
      <td>Male</td>
      <td>Mobile</td>
      <td>Organic</td>
      <td>NaN</td>
      <td>Credit Card</td>
      <td>2.83</td>
      <td>8.0</td>
      <td>3</td>
      <td>1</td>
      <td>1537.57</td>
      <td>2.63</td>
      <td>4</td>
      <td>9.25</td>
      <td>0.825</td>
      <td>3.33</td>
      <td>0</td>
      <td>0.5191</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>



```python
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output

if 'clf' not in globals():
    X = df.drop(columns=['Customer_ID', 'Purchase'])
    y = df['Purchase']
    num_features = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
    prep = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_features),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))]), cat_features)
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = Pipeline([('prep', prep), ('classifier', LogisticRegression(max_iter=1000, random_state=42))])
    clf.fit(X_train, y_train)

mem_dd = widgets.Dropdown(options=['All'] + sorted(df['Membership_Type'].dropna().unique().tolist()), value='All', description='Membership:')
src_dd = widgets.Dropdown(options=['All'] + sorted(df['Traffic_Source'].dropna().unique().tolist()), value='All', description='Traffic:')
dev_dd = widgets.Dropdown(options=['All'] + sorted(df['Device_Type'].dropna().unique().tolist()), value='All', description='Device:')
thresh_slider = widgets.FloatSlider(value=0.50, min=0.20, max=0.80, step=0.05, description='Threshold:', readout_format='.2f')
reset_btn = widgets.Button(description='Reset', button_style='info')
out_box = widgets.Output()

def render_shopsmart_dash(*args):
    with out_box:
        clear_output(wait=True)
        dff = df.copy()
        if mem_dd.value != 'All':
            dff = dff[dff['Membership_Type'] == mem_dd.value]
        if src_dd.value != 'All':
            dff = dff[dff['Traffic_Source'] == src_dd.value]
        if dev_dd.value != 'All':
            dff = dff[dff['Device_Type'] == dev_dd.value]
        if dff.empty:
            display(HTML("<p style='color:#B91C1C;'>No records match this filter combination.</p>"))
            return

        X_sub = dff.drop(columns=['Customer_ID', 'Purchase'])
        y_sub = dff['Purchase'].values
        probs = clf.predict_proba(X_sub)[:, 1]
        preds = (probs >= thresh_slider.value).astype(int)

        conv_rate = y_sub.mean() * 100
        avg_cart = dff['Cart_Value_INR'].mean()
        acc = accuracy_score(y_sub, preds)
        f1 = f1_score(y_sub, preds, zero_division=0)
        auc = roc_auc_score(y_sub, probs) if len(np.unique(y_sub)) > 1 else np.nan

        kpi_html = f"""
        <div style='font-family:Arial,sans-serif; margin-bottom:12px;'>
          <div style='background:#0F172A; color:#FFF; padding:10px 16px; border-radius:8px 8px 0 0; border-bottom:3px solid #FACC15;'>
            <b>ShopSmart Purchase Prediction Dashboard</b> <span style='float:right; color:#CBD5E1; font-size:12px;'>Sapphire IQ ML</span>
          </div>
          <div style='display:grid; grid-template-columns:repeat(5,1fr); gap:8px; background:#F8FAFC; padding:10px; border:1px solid #E2E8F0; border-radius:0 0 8px 8px;'>
            <div style='background:#FFF; padding:8px; border-left:4px solid #2563EB;'><b>RECORDS</b><br><span style='font-size:16px;'>{len(dff):,}</span></div>
            <div style='background:#FFF; padding:8px; border-left:4px solid #0D9488;'><b>CONV. RATE</b><br><span style='font-size:16px;'>{conv_rate:.2f}%</span></div>
            <div style='background:#FFF; padding:8px; border-left:4px solid #7C3AED;'><b>AVG CART (INR)</b><br><span style='font-size:16px;'>{avg_cart:,.0f}</span></div>
            <div style='background:#FFF; padding:8px; border-left:4px solid #D97706;'><b>ACCURACY</b><br><span style='font-size:16px;'>{acc:.3f}</span></div>
            <div style='background:#FFF; padding:8px; border-left:4px solid #16A34A;'><b>F1 / AUC</b><br><span style='font-size:16px;'>{f1:.3f} / {auc:.3f}</span></div>
          </div>
        </div>
        """
        display(HTML(kpi_html))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
        sns.histplot(probs[y_sub == 1], bins=20, color='#16A34A', alpha=0.6, label='Actual Purchase (1)', ax=axes[0])
        sns.histplot(probs[y_sub == 0], bins=20, color='#DC2626', alpha=0.5, label='No Purchase (0)', ax=axes[0])
        axes[0].axvline(thresh_slider.value, color='#0F172A', linestyle='--', lw=2, label=f'Threshold ({thresh_slider.value:.2f})')
        axes[0].set_title('Predicted Purchase Probability Distribution')
        axes[0].legend()

        cm = confusion_matrix(y_sub, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                    xticklabels=['Pred 0', 'Pred 1'], yticklabels=['Actual 0', 'Actual 1'])
        axes[1].set_title('Filtered Confusion Matrix')
        plt.tight_layout()
        plt.show()

def _reset(_):
    mem_dd.value = 'All'
    src_dd.value = 'All'
    dev_dd.value = 'All'
    thresh_slider.value = 0.50

for w in [mem_dd, src_dd, dev_dd, thresh_slider]:
    w.observe(render_shopsmart_dash, names='value')
reset_btn.on_click(_reset)

display(widgets.VBox([widgets.HBox([mem_dd, src_dd, dev_dd]), widgets.HBox([thresh_slider, reset_btn])]), out_box)
render_shopsmart_dash()
```


    VBox(children=(HBox(children=(Dropdown(description='Membership:', options=('All', 'New', 'Premium', 'Regular')…



    Output()



```python

```
