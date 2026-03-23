import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
df = pd.read_csv(r'C:\Users\Himani\Documents\projects\Marketing Campaign Analysis\bank-additional-full.csv', sep=';') 


df['y_binary'] = (df['y'] == 'yes').astype(int)
df['age_group'] = pd.cut(df['age'], bins=[18,30,40,50,60,100],
                         labels=['18-30','31-40','41-50','51-60','60+'])




conv = df.groupby('age_group')['y_binary'].mean().reset_index() 
plt.figure(figsize=(8,4)) 
sns.barplot(data=conv, x='age_group', y='y_binary') 
plt.title('Conversion rate by age group') 
plt.ylabel('Conversion rate') 
plt.savefig(r'C:\Users\Himani\Documents\projects\Marketing Campaign Analysis\conversion_by_age.png', dpi=150, bbox_inches='tight')


monthly = df.groupby('month')['y_binary'].mean() 
month_order = ['jan','feb','mar','apr','may','jun', 'jul','aug','sep','oct','nov','dec'] 
monthly = monthly.reindex(month_order) 
monthly.plot(kind='bar', figsize=(10,4), color='steelblue') 
plt.title('Conversion rate by month') 
plt.savefig(r'C:\Users\Himani\Documents\projects\Marketing Campaign Analysis\conversion_by_month.png', dpi=150)


plt.figure(figsize=(8,4)) 
df.boxplot(column='duration', by='y', figsize=(8,4)) 
plt.title('Call duration by outcome') 
plt.suptitle('') 
plt.savefig(r'C:\Users\Himani\Documents\projects\Marketing Campaign Analysis\duration_vs_outcome.png', dpi=150)




num_cols = df.select_dtypes(include=np.number).columns 
plt.figure(figsize=(10,8)) 
sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm') 
plt.title('Feature correlations') 
plt.savefig(r'C:\Users\Himani\Documents\projects\Marketing Campaign Analysis\correlation_heatmap.png', dpi=150)


from sklearn.preprocessing import LabelEncoder 
cat_cols = df.select_dtypes(include='object').columns.drop('y') 
df_model = df.copy() 
le = LabelEncoder() 
for col in cat_cols: 
    df_model[col] = le.fit_transform(df_model[col].astype(str)) 
    features = [c for c in df_model.columns if c not in ['y','y_binary','age_group']] 
    X = df_model[features] 
    y = df_model['y_binary']

from sklearn.model_selection import train_test_split 
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42, stratify=y )

from sklearn.ensemble import RandomForestClassifier 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import classification_report, roc_auc_score 
lr = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier(n_estimators=100, random_state=42) 
for name, model in [('Logistic Regression', lr), ('Random Forest', rf)]: 
    model.fit(X_train, y_train) 
    preds = model.predict(X_test) 
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1]) 
    print(f"\n{name}") 
    print(f"AUC: {auc:.3f}") 
    print(classification_report(y_test, preds))

importances = pd.Series(rf.feature_importances_, index=features) 
importances.nlargest(10).plot(kind='barh', figsize=(8,5), color='steelblue')
plt.title('Top 10 features by importance') 
plt.savefig(r'C:\Users\Himani\Documents\projects\Marketing Campaign Analysis\feature_importance.png', dpi=150)




