import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid')
loans=pd.read_csv('loan_data.csv')
print(loans.head().to_string(index=False))
loans.info()
print(loans.describe().to_string())
print('Missing values:',loans.isna().sum().sum())
print('Target counts:',loans['not.fully.paid'].value_counts().to_dict())

plt.figure(figsize=(9,5))
for k in [0,1]:
    loans.loc[loans['credit.policy']==k,'fico'].hist(bins=35,alpha=.55,label=f'Credit policy = {k}')
plt.legend();plt.xlabel('FICO');plt.ylabel('Count');plt.title('FICO score by credit policy');plt.show()

plt.figure(figsize=(9,5))
for k in [0,1]:
    loans.loc[loans['not.fully.paid']==k,'fico'].hist(bins=35,alpha=.55,label=f'Not fully paid = {k}')
plt.legend();plt.xlabel('FICO');plt.ylabel('Count');plt.title('FICO scores by repayment status');plt.show()

plt.figure(figsize=(10,5));sns.countplot(data=loans,x='purpose',hue='not.fully.paid');plt.xticks(rotation=25,ha='right');plt.tight_layout();plt.show()

sns.jointplot(data=loans,x='fico',y='int.rate',height=6,alpha=.35);plt.show()

sns.lmplot(data=loans,x='fico',y='int.rate',hue='credit.policy',col='not.fully.paid',height=4,aspect=1.15,scatter_kws={'alpha':.25,'s':12});plt.show()

from sklearn.model_selection import train_test_split
cat_feats=['purpose']
final_data=pd.get_dummies(loans,columns=cat_feats,drop_first=True,dtype=int)
print(final_data.head().to_string(index=False))
X=final_data.drop('not.fully.paid',axis=1);y=final_data['not.fully.paid']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.30,random_state=101,stratify=y)
print('Train:',X_train.shape,'Test:',X_test.shape)

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,recall_score,balanced_accuracy_score,f1_score
dtree=DecisionTreeClassifier(random_state=101).fit(X_train,y_train)
dt_pred=dtree.predict(X_test)
dt_acc=accuracy_score(y_test,dt_pred);dt_recall=recall_score(y_test,dt_pred);dt_bal=balanced_accuracy_score(y_test,dt_pred);dt_f1=f1_score(y_test,dt_pred)
print(classification_report(y_test,dt_pred,zero_division=0));print(confusion_matrix(y_test,dt_pred));print('Accuracy:',dt_acc,'Balanced accuracy:',dt_bal)
plt.figure(figsize=(5,4));sns.heatmap(confusion_matrix(y_test,dt_pred),annot=True,fmt='d',cmap='Blues');plt.xlabel('Predicted');plt.ylabel('Actual');plt.title('Decision tree confusion matrix');plt.show()

from sklearn.ensemble import RandomForestClassifier
rfc=RandomForestClassifier(n_estimators=200,random_state=101,n_jobs=-1).fit(X_train,y_train)
rf_pred=rfc.predict(X_test);rf_acc=accuracy_score(y_test,rf_pred);rf_recall=recall_score(y_test,rf_pred);rf_bal=balanced_accuracy_score(y_test,rf_pred);rf_f1=f1_score(y_test,rf_pred)
print(classification_report(y_test,rf_pred,zero_division=0));print(confusion_matrix(y_test,rf_pred));print('Accuracy:',rf_acc,'Balanced accuracy:',rf_bal)
plt.figure(figsize=(5,4));sns.heatmap(confusion_matrix(y_test,rf_pred),annot=True,fmt='d',cmap='Greens');plt.xlabel('Predicted');plt.ylabel('Actual');plt.title('Random forest confusion matrix');plt.show()

results=pd.DataFrame({'Accuracy':[dt_acc,rf_acc],'Balanced accuracy':[dt_bal,rf_bal],'Recall (class 1)':[dt_recall,rf_recall],'F1 (class 1)':[dt_f1,rf_f1]},index=['Decision Tree','Random Forest'])
print(results.round(4))
ax=results.plot.bar(figsize=(9,5),rot=0);ax.set_ylim(0,1);ax.set_ylabel('Score');ax.set_title('Test-set model comparison');plt.tight_layout();plt.show()