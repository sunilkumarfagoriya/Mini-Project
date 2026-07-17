import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

house_price_train = pd.read_csv('C:/Users/Lenovo/Desktop/python librarys/DataPreprocessing/house_price_train.csv')
house_price_test = pd.read_csv('C:/Users/Lenovo/Desktop/python librarys/DataPreprocessing/house_price_test.csv')

train = house_price_train.copy()
test = house_price_test.copy()

data = pd.concat([train.drop(columns = ['SalePrice']), test], axis = 0)

drop_cols = ["Id", "PoolQC", "MiscFeature", "Alley", "Fence"]

data.drop(columns = drop_cols, inplace = True, errors = 'ignore')

ordinal_maps = {

    "ExterQual": {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5},
    "ExterCond": {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5},
    "BsmtQual": {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5},
    "BsmtCond": {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5},
    "HeatingQC": {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5},
    "KitchenQual": {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5},
    "FireplaceQu": {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5},
    "GarageQual": {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5},
    "GarageCond": {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5},

    "BsmtExposure": {"None":0,"No":1,"Mn":2,"Av":3,"Gd":4},
    "LotShape": {"IR3":0,"IR2":1,"IR1":2,"Reg":3},
    "LandSlope": {"Sev":0,"Mod":1,"Gtl":2},
    "Functional": {"Sal":0,"Sev":1,"Maj2":2,"Maj1":3,"Mod":4,"Min2":5,"Min1":6,"Typ":7},
    "GarageFinish": {"None":0,"Unf":1,"RFn":2,"Fin":3},
    "PavedDrive": {"N":0,"P":1,"Y":2},

    "BsmtFinType1": {"None":0,"Unf":1,"LwQ":2,"Rec":3,"BLQ":4,"ALQ":5,"GLQ":6},
    "BsmtFinType2": {"None":0,"Unf":1,"LwQ":2,"Rec":3,"BLQ":4,"ALQ":5,"GLQ":6},
}








for col, mapping in ordinal_maps.items():
    if col in data.columns:
        data[col] = (
            data[col]
            .str.strip()
            .fillna('None')
            .map(mapping)
        )

for col, mapping in ordinal_maps.items():
    if col in data.columns:
        data[col] = data[col].fillna(data[col].mode()[0]).astype(int)

remaining_cat = data.select_dtypes(include = ['string', 'object']).columns

for col in remaining_cat:
    if(data[col].isnull().sum() > 0):
        data[col] = data[col].fillna(data[col].mode()[0])
    
data = pd.get_dummies(data, columns = remaining_cat, drop_first = True, dtype = int)

num_col = []

for col in data.columns:
    if(data[col].isnull().sum()):
        num_col.append(col)



