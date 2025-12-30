# IMPORT_NEEDED_LIBERIES:
# ================================================
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# DATA:
# ================================================
customer_data = pd.read_csv(r"C:\Users\sivan\Desktop\ML_DATASET\K_MEANS\SHOPPING_MALL\MALL_CUSTOMER_SEGMENTATION_DATA.csv")
customer_data = customer_data.drop("Customer ID",axis=1)
# print(customer_data.head())
# print(customer_data.describe())
# print(customer_data.shape)
# print(customer_data.columns)
# print(customer_data.isnull().sum())
# print(customer_data.info())
#

# CATEGORICAL_DATA:
# ==============================================
col = customer_data.columns
for  i in col:
    if customer_data[i].dtypes == "object":
        le = LabelEncoder()
        customer_data[i] = le.fit_transform(customer_data[i])


# ELBOW_METHOD:
# ==================================================
wcss = []
k = range(1,10)
for i in k:
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(customer_data)
    wcss.append(kmeans.inertia_)
# print(wcss)

plt.plot(k, wcss, marker='o')
plt.title("Elbow Method For Optimal K")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
# plt.show()

kmeans = KMeans(n_clusters=4, random_state=42)
labels = kmeans.fit_predict(customer_data)
customer_data['Cluster'] = labels

# print(customer_data['Cluster'])

# SCATTER_PLOT OF CLUSTER:
# ===================================================
plt.figure(figsize=(10,6))
plt.scatter(
    customer_data['Annual Income'],
    customer_data['Spending Score'],
    c=customer_data['Cluster'],
    cmap='viridis')

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.colorbar(label="Cluster")
# plt.show()


# MODEL_SAVE:
# ============================================================
import joblib

save_path = r"C:\Users\sivan\Desktop\ML_DATASET\K_MEANS\SHOPPING_MALL\CUSTOMER_SEGMENTATION.pkl"

joblib.dump(kmeans,save_path)

print("MODLEL_HAS_SAVED")

