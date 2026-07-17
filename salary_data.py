import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

salary_data = pd.read_csv('C:/Users/Lenovo/Desktop/python librarys/DataPreprocessing/salary_data.csv')

data = salary_data.copy()

print(data)
print(data.info())

plt.scatter(data['YearsExperience'], data['Salary'])

plt.show()