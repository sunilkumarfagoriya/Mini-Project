import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

mall_data = pd.read_csv('C:/Users/Lenovo/Desktop/python librarys/DataPreprocessing/Mall_Customers.csv')

data = mall_data.copy()

data.drop(columns = ['CustomerID'], inplace = True)

'''
print(data.head())

print(data.tail())

print(data.sample(5))

print(data.shape)

print(data.describe())

print(data.info())

print(data.columns)

print(data.dtypes)

'''

'''
print(data.isnull().sum())

print(data.duplicated().sum())

print(data['Genre'].value_counts())
'''

'''
fig, axes = plt.subplots(1, 3, figsize = (15, 5))

sns.histplot(data['Age'], ax = axes[0], kde = True)
axes[0].set_title('Age Distribution')

sns.histplot(data['Annual Income (k$)'], ax = axes[1], kde = True)
axes[1].set_title('Annual Income Distribution')

sns.histplot(data['Spending Score (1-100)'], ax = axes[2], kde = True)
axes[2].set_title('Spending Score Distribution')

plt.tight_layout()
plt.show()


fig, axes = plt.subplots(1, 3, figsize = (15, 5))

sns.boxplot(data['Age'], ax = axes[0])
sns.boxplot(data['Annual Income (k$)'], ax = axes[1])
sns.boxplot(data['Spending Score (1-100)'], ax = axes[2])

plt.tight_layout()
plt.show()
'''


'''
plt.figure(figsize = (8, 6))
sns.heatmap(data.corr(numeric_only = True), annot = True, cmap = 'coolwarm')

plt.title('Correleation Heatmap')
plt.show()


sns.pairplot(data, hue = 'Genre')

plt.show()
'''

'''
fig, axes = plt.subplots(1, 3, figsize = (15, 8))

sns.boxplot(x = 'Genre', y = 'Age', data = data, ax = axes[0])
sns.boxplot(x = 'Genre', y = 'Annual Income (k$)', data = data, ax = axes[1])
sns.boxplot(x = 'Genre', y = 'Spending Score (1-100)', data = data, ax = axes[2])

plt.tight_layout()
plt.show()
'''


data = pd.get_dummies(data = data, columns = ['Genre'], drop_first = True, dtype = 'int64')

'''
sns.scatterplot(x = 'Annual Income (k$)', y = 'Spending Score (1-100)', data = data, hue = 'Genre')
plt.show()

sns.pairplot(data = data, hue = 'Genre')
plt.show()
'''

column_name = data.columns
index_value = data.index

cluster_data = data[['Annual Income (k$)', 'Spending Score (1-100)']]

scale = StandardScaler()
cluster_data = scale.fit_transform(cluster_data)

wcss = []

for k in range(1, 11):

    model = KMeans(
        n_clusters = k,
        init = 'k-means++',
        n_init = 10,
        random_state = 42
    )

    model.fit(cluster_data)

    wcss.append(model.inertia_)

'''
plt.plot(range(1, 11), wcss, 'bo-')
plt.xlabel('K')
plt.ylabel('WCSS')
plt.grid(True)

plt.tight_layout()
plt.show()
'''

sil_list = []

for k in range(2, 11):

    model = KMeans(
        n_clusters = k,
        init = 'k-means++',
        n_init = 10,
        random_state = 42
    )

    labels = model.fit_predict(cluster_data)

    score = silhouette_score(cluster_data, labels)

    sil_list.append(score)

'''
plt.plot(range(2, 11), sil_list, 'bo-')
plt.xlabel('K')
plt.ylabel('Silhouette Score')
plt.grid(True)

plt.tight_layout()
plt.show()
'''

best_k = np.argmax(sil_list) + 2

# print(best_k)


kmeans_model = KMeans(
    n_clusters = best_k,
    init = 'k-means++',
    n_init = 10,
    random_state = 42
)

kmeans_model.fit(cluster_data)

labels = kmeans_model.labels_

plt.figure(figsize = (10, 6))

colors = ['red','blue','green','orange','purple']

for i in range(best_k):
    points = data[labels == i]
    plt.scatter(points['Annual Income (k$)'],
                points['Spending Score (1-100)'],
                c = colors[i],
                label = f'cluster {i+1}')
    
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Mall Customers Segments')
plt.tight_layout()
plt.legend()
plt.show()


data['Cluster'] = labels
print(data.groupby('Cluster').mean(numeric_only = True))
print(data)

'''
5 Clusters — Crystal Clear:
🟢 Green (Cluster 3):
Income  = 15-40k (Low)
Spending = 60-99 (High)
= "Carefree Spenders"
Kam income — phir bhi 
sab kuch spend kar dete hain! 😄

🔵 Blue (Cluster 2):
Income  = 60-140k (High)
Spending = 70-99  (High)
= "Premium Customers" ⭐
Sabse valuable!
Zyada kamate + Zyada spend!

🔴 Red (Cluster 1):
Income  = 40-75k  (Medium)
Spending = 40-60  (Medium)
= "Average Joes"
Mall ka core customer base!

🟠 Orange (Cluster 4):
Income  = 65-140k (High)
Spending = 1-40   (Low)
= "Miser Rich" 😄
Bahut kamate hain —
But spend nahi karte!

🟣 Purple (Cluster 5):
Income  = 15-40k (Low)
Spending = 1-40  (Low)
= "Careful Poor"
Kam kamate —
Samajhdari se spend karte hain!

Business Strategy:
🔵 Premium → VIP membership!
🟢 Carefree → Trendy products!
🔴 Average → Loyalty points!
🟠 Miser Rich → Premium value deals!
🟣 Careful Poor → Budget offers!
'''

