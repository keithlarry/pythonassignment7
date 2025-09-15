import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# For displaying plots in Jupyter Notebook
%matplotlib inline

# Error handling for dataset loading
try:
    from sklearn.datasets import load_iris

    # Load the iris dataset from sklearn
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print("Dataset loaded successfully!")
except Exception as e:
    print(f"Error loading dataset: {e}")

# Display the first few rows
df.head()

# Check data types and structure
df.info()

# Check for missing values
df.isnull().sum()

# Describe numerical features
df.describe()

# Group by species
grouped = df.groupby('species').mean()
grouped

# Simulate a time series
df['index'] = range(len(df))
df_sorted = df.sort_values('index')

plt.figure(figsize=(10, 5))
plt.plot(df_sorted['index'], df_sorted['sepal length (cm)'], label='Sepal Length')
plt.plot(df_sorted['index'], df_sorted['petal length (cm)'], label='Petal Length')
plt.title('Simulated Sepal and Petal Length Over Time')
plt.xlabel('Index')
plt.ylabel('Length (cm)')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(x=grouped.index, y=grouped['petal length (cm)'], palette='Set2')
plt.title('Average Petal Length per Species')
plt.ylabel('Petal Length (cm)')
plt.xlabel('Species')
plt.show()

plt.figure(figsize=(8, 5))
plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
plt.title('Histogram of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='deep')
plt.title('Sepal Length vs. Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.show()
