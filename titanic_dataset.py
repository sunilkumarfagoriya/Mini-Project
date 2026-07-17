import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PowerTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import StratifiedKFold

titanic_data = pd.read_csv('C:/Users/Lenovo/Desktop/python librarys/DataPreprocessing/titanic_dataset.csv')

data = titanic_data.copy()

data['Title'] = data['Name'].str.extract(r' ([a-zA-Z]+)\.')

data['Title'] = data['Title'].apply(lambda x:  x if(x in ['Mr','Miss','Mrs','Master']) else 'Other')

data['FamilySize'] = data['SibSp'] + data['Parch'] + 1

data['IsAlone'] = (data['FamilySize'] == 1).astype(int)

data.drop(columns = ['PassengerId', 'Name', 'Ticket', 'SibSp', 'Parch'], inplace = True)

drop_cols = list()

for col in data.columns:
    if(data[col].isnull().sum()/len(data)*100 >= 70):
        drop_cols.append(col)
    
data.drop(columns = drop_cols, inplace = True)


'''
missing_cols = data.isnull().sum()/len(data)*100
missing_cols = missing_cols[missing_cols > 0].index.tolist()

for col in missing_cols:
    if(data[col].dtype in ['object', 'bool']):
        data[col] = data[col].fillna(data[col].mode()[0])
    elif(abs(data[col].skew()) > 1):
        data[col] = data[col].fillna(data[col].median())
    else:
        data[col] = data[col].fillna(data[col].mean())

'''

'''
for col in data.columns:
    if(data[col].nunique() < 20):
        print(data.groupby(col)['Survived'].mean())
        sns.barplot(x = 'Survived', y = col, data = data)
        # sns.lineplot(x = 'Survived', y = col, data = data)
        # sns.regplot(x = col, y = 'Survived', data = data)
    else:
        sns.boxplot(x = 'Survived', y = col, data = data)
        # sns.violinplot(x = 'Survived', y = col, data = data)       
    
    plt.show()
'''

'''
data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})

data = pd.get_dummies(data, columns = ['Title', 'Embarked'], drop_first = True, dtype = int)

'''


num_cols = data.select_dtypes(include = ['int64', 'float64']).columns.drop('Survived').tolist()
cat_cols = data.select_dtypes(include = ['object', 'bool']).columns.tolist()

threshold = 0.05 * len(data)

cat_cols += [x for x in num_cols if data[x].nunique() < threshold]

num_cols = [x for x in num_cols if x not in cat_cols]

num_pipeline = Pipeline([
    ('impute', SimpleImputer(strategy = 'median')),
    ('power', PowerTransformer()),
    ('scale', StandardScaler())
])

cat_pipeline = Pipeline([
    ('impute', SimpleImputer(strategy = 'most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown = 'ignore'))
])

preprocessore = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

X = data.drop(columns = ['Survived'])
y = data['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

pipeline = Pipeline([
    ('preprocessing', preprocessore),
    ('model', RandomForestClassifier(random_state = 42))
])

params = {
    'model__n_estimators': [100, 200, 300, 400],
    'model__max_depth': [3, 8, 10, 15],
    'model__min_samples_split': [2, 5, 10],
    'model__min_samples_leaf': [2, 4, 7, 10],
    'model__max_features': ['sqrt', 'log2']
}

cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

random_grid = RandomizedSearchCV(
    pipeline,
    params,
    n_iter = 20,
    cv = cv,
    scoring = 'f1',
    n_jobs = -1
)

random_grid.fit(X_train, y_train)

best = random_grid.best_params_

params = {
    'model__n_estimators': [
        best['model__n_estimators']-50,
        best['model__n_estimators'],
        best['model__n_estimators']+50
    ],
    'model__max_depth': [
        best['model__max_depth']-2,
        best['model__max_depth'],
        best['model__max_depth']+2
    ],
    'model__min_samples_split':[
        best['model__min_samples_split']-2,
        best['model__min_samples_split'],
        best['model__min_samples_split']+2
    ],
    'model__min_samples_leaf': [
        best['model__min_samples_leaf']-2,
        best['model__min_samples_leaf'],
        best['model__min_samples_leaf']+2
    ],
    'model__max_features': ['sqrt', 'log2']
}

for param in params:
    try:
        params[param] = [x for x in params[param] if x > 0]
    except TypeError:
        pass


grid = GridSearchCV(
    random_grid.best_estimator_,
    params,
    cv = cv,
    scoring = 'f1',
    n_jobs = -1
)

grid.fit(X_train, y_train)

y_pred = grid.predict(X_test)
y_prob = grid.predict_proba(X_test)[:, 1]


precision, recall, threshold = precision_recall_curve(y_test, y_prob)
f1_score = (2* precision * recall) / (precision + recall + 1e-9)
best_idx = np.argmax(f1_score)
best_t = threshold[best_idx]

cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

score = cross_val_score(grid.best_estimator_, X_train, y_train, cv = cv, scoring = 'f1')

print(score.mean())

