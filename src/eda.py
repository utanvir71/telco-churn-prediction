import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

def plot_class_distribution(y: pd.Series) ->None:
    """Plots the distribusion of target classes."""
    plt.figure(figsize=(6,4))
    sns.countplot(x=y)
    plt.title("Churn Class Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Count")
    plt.show()

def plot_numeric_distribusions(df: pd.DataFrame, numeric_cols: list) -> None:
    """Histograms for numeric features."""
    df[numeric_cols].hist(bins=30, figsize=(15,10), color='skyblue', edgecolor='black')
    plt.suptitle("Distribution of Numeric Features")
    plt.tight_layout()
    plt.show()

def plot_correlation_heatmap(df: pd.DataFrame) ->None:
    """Plots correlation heatmap for numerical variables"""
    plt.figure(figsize=(20,16))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm', annot_kws={'size':8}, linewidths=0.5, linecolor='white', cbar_kws={'shrink': 0.5}, square=True)
    plt.title('Correlation Heatmap')
    plt.xticks(rotation=45, ha='right', fontsize=16)
    plt.yticks(fontsize=9)
    plt.show()

def plot_categorical_vs_target(df:pd.DataFrame, target_col: str, cat_cols:list)->None:
    """Bar plots of categorical features vs target."""
    for col in cat_cols:
        plt.figure(figsize=(8,4))
        sns.barplot(x=col, y=target_col, data=df)
        plt.title(f"{col} vs {target_col}")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.show()
    
def plot_boxplots(df: pd.DataFrame, numeric_cols: list, target_col: str) -> None:
    """Bar plots of categorical features vs target."""
    for col in numeric_cols:
        plt.figure(figsize=(8,4))
        sns.boxplot(x=target_col, y=col, data=df)
        plt.title(f"{col} vs {target_col}")
        plt.tight_layout()
        plt.show()

