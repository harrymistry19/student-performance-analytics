# 1. Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Load the dataset
df = pd.read_csv("students.csv")

# 3. View first few rows
print("First 5 rows of dataset:")
print(df.head())

# 4. Dataset information
print("\nDataset Info:")
print(df.info())

# 5. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 6. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 7. Basic statistics
print("\nAverage Math Score:", df["math_score"].mean())
print("Maximum Study Hours:", df["study_hours"].max())

# 8. Score distribution
df[["math_score", "reading_score", "writing_score"]].hist(
    bins=10, figsize=(8, 5)
)
plt.suptitle("Score Distribution")
plt.show()

# 9. Study hours vs math score
sns.scatterplot(
    x="study_hours",
    y="math_score",
    data=df
)
plt.title("Study Hours vs Math Score")
plt.show()

# 10. Gender-wise math score comparison
sns.boxplot(
    x="gender",
    y="math_score",
    data=df
)
plt.title("Math Score by Gender")
plt.show()
