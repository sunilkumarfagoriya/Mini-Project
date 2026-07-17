import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import roc_curve, roc_auc_score, classification_report, precision_recall_curve
from sklearn.naive_bayes import MultinomialNB

loan_data = pd.read_csv('C:/Users/Lenovo/AppData/Local/Temp/ec126e03-26bf-4aaf-aa45-9881d79e348f_loan.csv.zip.48f/loan.csv', nrows = 90000)

data = loan_data.copy()

data = data[data['loan_status'].isin(['Fully Paid', 'Charged Off', 'Late (31-120 days)', 'Late (16-30 days)'])]

data['loan_status'] = data['loan_status'].apply(
    lambda x: 0 if x == 'Fully Paid' else 1
)

cols_to_drop = [
    col for col in data.columns
    if (data[col].isnull().sum()/len(data)*100 > 80) or (data[col].nunique() == 1)
]

data.drop(columns = cols_to_drop, inplace = True)

date_cols = ['issue_d', 'earliest_cr_line', 'last_credit_pull_d']

for col in date_cols:
    data[col] = pd.to_datetime(data[col], format = '%b-%Y', errors = 'coerce')
    
    data[col+'_month'] = data[col].dt.month
    data[col+'_year'] = data[col].dt.year

    data.drop(columns = col, inplace = True)

num_cols = data.select_dtypes(include = ['int64', 'float64', 'number']).columns
cat_cols = data.select_dtypes(include = ['string', 'object', 'bool']).columns

date_cols = [col for col in data.columns if 'mths_since' in col]

for col in date_cols:
    data[col] = data[col].fillna(-1)

for col in num_cols:
    if(data[col].nunique() < 20):
        data[col] = data[col].fillna(data[col].mode()[0])
    elif(abs(data[col].skew()) < 1):
        data[col] = data[col].fillna(data[col].mean())
    else:
        data[col] = data[col].fillna(data[col].median())

for col in cat_cols:
    data[col] = data[col].fillna(data[col].mode()[0])

data.drop(columns = ['emp_title', 'last_pymnt_d'], inplace = True)

data['loan_to_income'] = data['loan_amnt'] / (data['annual_inc'] + 1)

data['credit_stress'] = data['dti'] * data['loan_amnt']

data['utilization'] = data['revol_bal'] / data['total_rev_hi_lim']

select_Digit = ['emp_length', 'term']

for col in select_Digit:
    data[col] = data[col].str.extract(r'(\d+)')
    data[col] = data[col].fillna(-1).astype('int64')

# print(pd.crosstab(data['purpose'], data['loan_status'], normalize = 'index'))
# print(data.groupby('loan_status')['loan_to_income'].median())
# print(data.groupby('loan_status')['credit_stress'].median())

data.drop(columns = ['title', 'zip_code', 'addr_state'], inplace = True)

grade_map = {'A':1, 'B':2, 'C':3, 'D':4, 'E':5, 'F':6, 'G':7}

data['grade'] = data['grade'].map(grade_map)

data = pd.get_dummies(data, columns = [
    'sub_grade', 'home_ownership',
    'verification_status', 'purpose',
    'initial_list_status', 'application_type',
    'disbursement_method'],
    drop_first = True, dtype = int
)

leakage_cols = [
    'total_pymnt',
    'total_pymnt_inv',
    'total_rec_prncp',
    'total_rec_int',
    'total_rec_late_fee',
    'last_pymnt_amnt',
    'out_prncp',
    'out_prncp_inv'
]

data.drop(columns = leakage_cols, inplace = True, errors = 'ignore')

for col in data.columns:
    if(abs(data[col].skew()) > 1 and col != 'loan_status'):
        data[col] = data[col].apply(lambda x: np.log1p(x) if x > -1 else x)


data.replace([np.inf, -np.inf], np.nan, inplace = True)
data.fillna(0, inplace = True)


X = data.drop(columns = ['loan_status'])
y = data['loan_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

