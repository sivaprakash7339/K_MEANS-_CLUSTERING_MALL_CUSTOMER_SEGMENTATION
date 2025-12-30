# Mall Customer Segmentation using K-Means Clustering

## Project Overview
This project uses the K-Means clustering algorithm to segment mall customers based on their purchasing behavior.
It helps businesses understand customer groups and plan targeted marketing strategies.

## Dataset Description
Columns used:
- Age
- Gender
- Annual Income
- Spending Score

(Customer ID is removed as it does not affect clustering)

## Algorithm Used
- K-Means Clustering (Unsupervised Learning)

## Steps Performed
1. Load customer data
2. Encode categorical features (Gender)
3. Apply Elbow Method to find optimal number of clusters
4. Train K-Means model with optimal K
5. Assign cluster labels to customers
6. Visualize clusters using scatter plot
7. Save trained K-Means model

## Use Case
- Customer segmentation
- Marketing strategy planning
- Identifying high-value and low-value customers

## Model Output
Each customer is assigned a cluster number representing a customer segment.
