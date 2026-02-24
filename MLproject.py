import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno


header_names = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

df = pd.read_csv("./adult.csv", header=None, names=header_names)

print("Data types:\n", df.dtypes)
print("Basic statistics:\n", df.describe())
print(df.describe(include='object'))
duplicate_rows = df[df.duplicated()]


before = df.shape[0]


df = df.drop_duplicates()

after = df.shape[0]


print("Number of duplicate rows removed:", before - after)



print("Remaining duplicate rows:", df.duplicated().sum())

# Identify categorical and numerical columns
categorical_cols = df.select_dtypes(include='object').columns.tolist()
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

print("Categorical columns:", categorical_cols)
print("Numerical columns:", numerical_cols)

# Create histograms for all numerical columns
df[numerical_cols].hist(figsize=(12, 10), bins=30, edgecolor='black')
plt.suptitle("Histograms of Numerical Features", fontsize=16)
plt.tight_layout()
plt.show()


# Create histograms for numerical features
df[numerical_cols].hist(figsize=(12, 10), bins=30, edgecolor='black')
plt.suptitle("Histograms of Numerical Features", fontsize=16)
plt.tight_layout()
plt.show()


# Create box plots for numerical features
plt.figure(figsize=(15, 6))
df[numerical_cols].plot(kind='box', subplots=True, layout=(1, len(numerical_cols)), sharey=False)
plt.suptitle("Box Plots of Numerical Features", fontsize=16)
plt.tight_layout()
plt.show()

categorical_cols = ['education', 'workclass', 'occupation']  # Add more if needed

# Create count plots for each categorical feature
for col in categorical_cols:
    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x=col, order=df[col].value_counts().index)
    plt.title(f"Distribution of {col.capitalize()}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Example: Box plot of age grouped by income
plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x='income', y='age')
plt.title("Age Distribution by Income")
plt.tight_layout()
plt.show()

# You can repeat this for other numerical features
numerical_cols = ['age', 'hours_per_week']  # Add more if needed
df.columns = df.columns.str.strip().str.lower().str.replace('-', '_')
for col in numerical_cols:
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x='income', y=col)
    plt.title(f"{col.capitalize()} by Income")
    plt.tight_layout()
    plt.show()

# Count how many ' ?' values exist in each column
for col in df.columns:
    missing_count = (df[col] == ' ?').sum()
    if missing_count > 0:
        print(f"Column '{col}' has {missing_count} missing values.")

    # Replace ' ?' with actual NaN values
df.replace(' ?', np.nan, inplace=True)

# Check total missing values per column
print("Missing values after replacement:\n", df.isnull().sum())


categorical_cols = df.select_dtypes(include='object').columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)  # or use 'Missing'
        # df[col].fillna('Missing', inplace=True)

for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)  # or use mean
        # df[col].fillna(df[col].mean(), inplace=True)

missing_summary = df.isnull().sum()
print("Remaining missing values:\n", missing_summary[missing_summary > 0])





