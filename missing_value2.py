import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

titanic_data = pd.read_csv('C:/Users/Lenovo/Desktop/python librarys/DataPreprocessing/titanic.csv')

data = titanic_data.copy()

print(data)
print(data.info())
print(data.describe())
print(data.shape)

print(data.isnull().sum())
print(data.isnull().sum().sum())
print(data.isnull().sum()/data.shape[0]*100)
print(data.isnull().sum()/len(data)*100)

data.drop(['PassengerId','Ticket'], axis = 1, inplace = True)

data['Title'] = data['Name'].str.extract(' ([a-zA-Z]+)\.')
data.drop('Name', axis = 1, inplace = True)
print(data['Title'])
print(data.info())

data['has_Cabin'] = data['Cabin'].notnull().astype(int)
data.drop('Cabin', axis = 1, inplace = True)
print(data['has_Cabin'])
print(data.info())

'''
le = LabelEncoder()
data['Sex'] = le.fit_transform(data['Sex'])
print(data['Sex'])
print(data.info())
'''

data['Sex'] = data['Sex'].map({'male':0, 'female': 1})

data['Family_size'] = data['SibSp'] + data['Parch'] + 1
data['IsAlone'] = (data['Family_size'] == 1).astype(int)
data.drop(['SibSp', 'Parch'], axis = 1, inplace = True)
print(data)
print(data.info())

print(data['Age'].dtype)
data['Age'] = data['Age'].fillna(data['Age'].median())
print(data['Age'])
print(data)

data = pd.get_dummies(data, columns = ['Embarked', 'Pclass', 'Title'], drop_first = True)
print(data)
print(data.info())

if(data['Fare'].isnull().sum() > 0):
    data['Fare'] = data['Fare'].fillna(data['Fare'].median())

X = data.drop('Survived', axis = 1)
y = data['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

print('hello here is a data with before scaler -> ')
print(X_train)
print(X_test)
print(y_train)
print(y_test)

X_index = X_train.index
X_column = X_train.columns

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print('hello here is a data with after scaler -> ')
print(X_train)
print(X_test)
print(y_train)
print(y_test)

X_train = pd.DataFrame(X_train, columns = X_column, index = X_index)
print(X_train)

logistic = LogisticRegression()
logistic.fit(X_train, y_train)
logistic_pred = logistic.predict(X_test)
print(y_test)
print(logistic_pred)

accuracy = accuracy_score(y_test, logistic_pred)
print(accuracy)

