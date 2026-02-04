"""
Correlation Analysis Module
============================

Functions for calculating and analyzing correlations in movie data.
"""

import pandas as pd
import numpy as np


def calculate_correlation(df, method='pearson', numeric_only=True):
    """
    Calculate correlation matrix for numeric columns.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    method : str
        Correlation method: 'pearson', 'kendall', or 'spearman'
    numeric_only : bool
        Only use numeric columns
        
    Returns:
    --------
    pd.DataFrame
        Correlation matrix
    """
    print(f"Calculating {method.capitalize()} correlation...")
    corr_matrix = df.corr(method=method, numeric_only=numeric_only)
    print(f"Correlation matrix shape: {corr_matrix.shape}")
    return corr_matrix


def calculate_all_correlations(df):
    """
    Calculate correlation using all three methods.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    dict
        Dictionary with correlation matrices for each method
    """
    correlations = {
        'pearson': calculate_correlation(df, method='pearson'),
        'kendall': calculate_correlation(df, method='kendall'),
        'spearman': calculate_correlation(df, method='spearman')
    }
    
    return correlations


def get_correlation_pairs(correlation_matrix):
    """
    Get all correlation pairs from correlation matrix.
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        Correlation matrix
        
    Returns:
    --------
    pd.Series
        Unstack correlation pairs
    """
    corr_pairs = correlation_matrix.unstack()
    return corr_pairs


def get_sorted_correlations(correlation_matrix, ascending=True):
    """
    Get sorted correlation pairs.
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        Correlation matrix
    ascending : bool
        Sort order
        
    Returns:
    --------
    pd.Series
        Sorted correlation pairs
    """
    corr_pairs = get_correlation_pairs(correlation_matrix)
    sorted_pairs = corr_pairs.sort_values(kind="quicksort", ascending=ascending)
    return sorted_pairs


def get_strong_correlations(correlation_matrix, threshold=0.5):
    """
    Get correlation pairs with absolute value above threshold.
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        Correlation matrix
    threshold : float
        Minimum absolute correlation value
        
    Returns:
    --------
    pd.Series
        Strong correlation pairs
    """
    sorted_pairs = get_sorted_correlations(correlation_matrix)
    strong_pairs = sorted_pairs[abs(sorted_pairs) > threshold]
    
    print(f"\nStrong correlations (|r| > {threshold}):")
    print("=" * 60)
    print(strong_pairs)
    
    return strong_pairs


def analyze_target_correlations(correlation_matrix, target_column='gross', top_n=10):
    """
    Analyze correlations with a specific target column.
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        Correlation matrix
    target_column : str
        Target column name
    top_n : int
        Number of top correlations to return
        
    Returns:
    --------
    pd.Series
        Correlations with target, sorted by absolute value
    """
    if target_column not in correlation_matrix.columns:
        print(f"Error: '{target_column}' not found in correlation matrix")
        return None
    
    target_corr = correlation_matrix[target_column].copy()
    
    # Remove self-correlation
    target_corr = target_corr.drop(target_column)
    
    # Sort by absolute value
    target_corr_sorted = target_corr.abs().sort_values(ascending=False)
    
    print(f"\nTop {top_n} features correlated with '{target_column}':")
    print("=" * 60)
    
    for feature in target_corr_sorted.head(top_n).index:
        corr_value = target_corr[feature]
        print(f"{feature:20s}: {corr_value:7.4f}")
    
    return target_corr.loc[target_corr_sorted.index]


def compare_correlation_methods(df, target='gross'):
    """
    Compare correlation values across different methods.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target : str
        Target column for comparison
        
    Returns:
    --------
    pd.DataFrame
        Comparison of correlation values
    """
    methods = ['pearson', 'kendall', 'spearman']
    results = {}
    
    for method in methods:
        corr_matrix = calculate_correlation(df, method=method)
        if target in corr_matrix.columns:
            results[method] = corr_matrix[target].drop(target)
    
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values('pearson', key=abs, ascending=False)
    
    print("\nCorrelation Comparison:")
    print("=" * 60)
    print(comparison_df)
    
    return comparison_df


def correlation_summary(df, target='gross', threshold=0.3):
    """
    Generate a comprehensive correlation summary.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target : str
        Target column
    threshold : float
        Threshold for highlighting correlations
        
    Returns:
    --------
    dict
        Dictionary containing various correlation analyses
    """
    print("\n" + "=" * 80)
    print("CORRELATION ANALYSIS SUMMARY")
    print("=" * 80)
    
    # Calculate correlations
    correlations = calculate_all_correlations(df)
    
    # Analyze target correlations
    print(f"\n--- Pearson Correlation with '{target}' ---")
    target_corr = analyze_target_correlations(
        correlations['pearson'], 
        target_column=target
    )
    
    # Get strong correlations
    print(f"\n--- Strong Correlations (Pearson, |r| > {threshold}) ---")
    strong_corr = get_strong_correlations(correlations['pearson'], threshold=threshold)
    
    # Compare methods
    print(f"\n--- Method Comparison for '{target}' ---")
    method_comparison = compare_correlation_methods(df, target=target)
    
    summary = {
        'correlation_matrices': correlations,
        'target_correlations': target_corr,
        'strong_correlations': strong_corr,
        'method_comparison': method_comparison
    }
    
    return summary


def save_correlation_results(correlation_matrix, filepath):
    """
    Save correlation matrix to CSV file.
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        Correlation matrix to save
    filepath : str
        Output file path
    """
    try:
        correlation_matrix.to_csv(filepath)
        print(f"\nCorrelation matrix saved to {filepath}")
    except Exception as e:
        print(f"Error saving correlation matrix: {e}")


if __name__ == "__main__":
    print("Correlation Analysis Module - Functions available:")
    print("- calculate_correlation()")
    print("- calculate_all_correlations()")
    print("- get_correlation_pairs()")
    print("- get_sorted_correlations()")
    print("- get_strong_correlations()")
    print("- analyze_target_correlations()")
    print("- compare_correlation_methods()")
    print("- correlation_summary()")
    print("- save_correlation_results()")