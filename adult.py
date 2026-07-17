import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

adult_data = pd.read_csv('C:/Users/Lenovo/Desktop/python librarys/DataPreprocessing/adult.csv')

data = adult_data.copy()

print(data)
print(data.info())
print(data.describe())
print(data.describe(include = 'all'))
print(data.shape)

print(data.isnull().sum())
print(data.isnull().sum().sum())
print(data.isnull().sum()/data.shape[0]*100)
print(data.isnull().sum()/len(data)*100)


# remove all duplicated row data

print(data[data.duplicated()].shape)
print(data[data.duplicated()].sum())
print(data[data.duplicated()])

data.drop_duplicates(inplace = True)
print(data[data.duplicated()])


# heandle messing data

print(data['workclass'].value_counts())
data['workclass'] = data['workclass'].replace('?', np.nan)
print(data['workclass'].value_counts())
print(data['workclass'].isnull().sum())

# reduce categ. in workclass feature
data['workclass'] = data['workclass'].replace({
    'Federal-gov': 'Government',
    'Local-gov': 'Government',
    'State-gov': 'Government',
    'Self-emp-inc': 'Self-employed',
    'Self-emp-not-inc': 'Self-employed'
})
print(data['workclass'].value_counts())

data['workclass'] = data['workclass'].fillna(data['workclass'].mode()[0])
print(data['workclass'].value_counts())
print(data['workclass'].isnull().sum())

# create categ. features in data
data = pd.get_dummies(data, columns = ['workclass'], drop_first = True, dtype = int)
print(data.info())

for col in data.columns:
    print(data[col].value_counts())

# heandling messing data in occupation feature
print(data['occupation'].value_counts())
data['occupation'] = data['occupation'].replace('?', np.nan)
print(data['occupation'].value_counts())
data['occupation'] = data['occupation'].fillna(data['occupation'].mode()[0])
print(data['occupation'].value_counts())
print(data['occupation'].nunique())

# group categries in occupation feature
rare = data['occupation'].value_counts()
print(rare)
rare = rare[rare < 1000].index
print(rare)
data['occupation'] = data['occupation'].replace(rare, 'other')
print(data['occupation'].value_counts())
print(data['occupation'].nunique())

# encode occupation feature with one_hot encoding
data = pd.get_dummies(data, columns = ['occupation'], drop_first = True, dtype = int)
print(data.info())

# heandling messing data in native.country feature
print(data['native.country'].value_counts())
print(data['native.country'].nunique())
data['native.country'] = data['native.country'].replace('?', np.nan).fillna(data['native.country'].mode()[0])
print(data['native.country'].value_counts())
print(data['native.country'].nunique())

# heandle messy categoris in native.country feature
print(data['native.country'].value_counts())
print(data['native.country'].nunique())
rare = data['native.country'].value_counts()
print(rare)
rare = rare[rare < 100].index
print(rare)
data['native.country'] = data['native.country'].replace(rare, 'other')

# encoding on native.country feature to use one_hot encoding
data = pd.get_dummies(data, columns = ['native.country'], drop_first = True, dtype = int)
print(data.info())

# print all feature value_counts to chack messing value
for col in data.columns:
    print(data[col].value_counts())

# drop education feature because categories of education feature is already present in education.num feature that's why drop education feature
data.drop('education', axis = 1, inplace = True)
print(data.info())

# encode sex feature with use mapping encoder
print(data['sex'])
data['sex'] = data['sex'].map({'Male' : 0, 'Female' : 1})
print(data['sex'])

# encode race feature with useing one-hot encoder
print(data['race'].value_counts())
data = pd.get_dummies(data, columns = ['race'], drop_first = True, dtype = int)
print(data.info())

# reduce categories in marital.status feature
print(data['marital.status'].value_counts())
data['marital.status'] = data['marital.status'].replace({
    'Married-civ-spouse': 'Married',
    'Married-spouse-absent': 'Married',
    'Married-AF-spouse': 'Married'
})

# encode marital.status feature with using one-hot encoder
data = pd.get_dummies(data, columns = ['marital.status'], drop_first = True, dtype = int)
print(data.info())

# encode relationship feature with using one-hot encoder
print(data['relationship'].value_counts())
data = pd.get_dummies(data, columns = ['relationship'], drop_first = True, dtype = int)
print(data.info())

# encode income feature with using map encoder
print(data['income'].value_counts())
data['income'] = data['income'].map({
    '<=50K': 0,
    '>50K': 1
})
print(data['income'].value_counts())

# chack dtype of overall data 
print(data.info())

# replace '.' in '_' on data.columns
data.columns = data.columns.str.replace('.', '_')
print(data.columns)

# select X, y data for train test split
X = data.drop('income', axis = 1)
y = data['income']

# use train_test_split on X and y
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
print(X_train)
print(X_test)
print(y_train)
print(y_test)

# store columns and index of X_train
X_columns = X_train.columns
X_index = X_train.index

# use scaler to scale X_train, X_test with using Standard Scaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print(X_train)
print(X_test)

# show data in DataFrame to readable for human
X_train = pd.DataFrame(X_train, columns = X_columns, index = X_index)
print(X_train)

