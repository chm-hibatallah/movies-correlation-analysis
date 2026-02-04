"""
Feature Engineering Module
===========================

Functions for creating and transforming features in movie data.
"""

import pandas as pd
import numpy as np


def extract_year(df, date_column='released', new_column='year'):
    """
    Extract year from a date column.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    date_column : str
        Name of the date column
    new_column : str
        Name for the new year column
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with new year column
    """
    df_copy = df.copy()
    
    # Extract year (handle both datetime and string formats)
    if df_copy[date_column].dtype == 'object':
        df_copy[new_column] = df_copy[date_column].astype(str).str[:4]
    else:
        df_copy[new_column] = pd.to_datetime(df_copy[date_column]).dt.year
    
    print(f"Year extracted from '{date_column}' into '{new_column}'")
    print(f"Year range: {df_copy[new_column].min()} - {df_copy[new_column].max()}")
    
    return df_copy


def numerize_categorical(df, columns=None):
    """
    Convert categorical columns to numeric codes.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    columns : list, optional
        List of columns to numerize. If None, all object columns will be converted.
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with numerized columns
    """
    df_numerized = df.copy()
    
    if columns is None:
        # Identify all object (categorical) columns
        columns = df_numerized.select_dtypes(include=['object']).columns.tolist()
    
    print(f"Numerizing categorical columns: {columns}")
    
    for col_name in columns:
        if col_name in df_numerized.columns:
            if df_numerized[col_name].dtype == 'object':
                df_numerized[col_name] = df_numerized[col_name].astype('category')
                df_numerized[col_name] = df_numerized[col_name].cat.codes
                print(f"  - {col_name}: {df[col_name].nunique()} unique values converted")
    
    return df_numerized


def factorize_columns(df):
    """
    Apply factorization to all columns for correlation analysis.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with all columns factorized
    """
    print("Applying factorization to all columns...")
    df_factorized = df.apply(lambda x: x.factorize()[0])
    print(f"Shape after factorization: {df_factorized.shape}")
    return df_factorized


def create_revenue_bins(df, revenue_column='gross', bins=5, labels=None):
    """
    Create binned categories for revenue.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    revenue_column : str
        Name of revenue column
    bins : int or list
        Number of bins or bin edges
    labels : list, optional
        Labels for bins
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with new binned column
    """
    df_copy = df.copy()
    
    if labels is None:
        labels = [f'Bin_{i+1}' for i in range(bins if isinstance(bins, int) else len(bins)-1)]
    
    df_copy[f'{revenue_column}_category'] = pd.cut(
        df_copy[revenue_column], 
        bins=bins, 
        labels=labels
    )
    
    print(f"\nRevenue bins created:")
    print(df_copy[f'{revenue_column}_category'].value_counts().sort_index())
    
    return df_copy


def create_budget_to_gross_ratio(df, budget_col='budget', gross_col='gross'):
    """
    Create a ratio of budget to gross earnings.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    budget_col : str
        Budget column name
    gross_col : str
        Gross earnings column name
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with new ratio column
    """
    df_copy = df.copy()
    
    # Avoid division by zero
    df_copy['budget_gross_ratio'] = np.where(
        df_copy[budget_col] != 0,
        df_copy[gross_col] / df_copy[budget_col],
        0
    )
    
    print(f"\nBudget to Gross Ratio created:")
    print(f"Mean ratio: {df_copy['budget_gross_ratio'].mean():.2f}")
    print(f"Median ratio: {df_copy['budget_gross_ratio'].median():.2f}")
    
    return df_copy


def create_profit_column(df, budget_col='budget', gross_col='gross'):
    """
    Create a profit column (gross - budget).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    budget_col : str
        Budget column name
    gross_col : str
        Gross earnings column name
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with new profit column
    """
    df_copy = df.copy()
    df_copy['profit'] = df_copy[gross_col] - df_copy[budget_col]
    
    print(f"\nProfit column created:")
    print(f"Mean profit: ${df_copy['profit'].mean():,.0f}")
    print(f"Median profit: ${df_copy['profit'].median():,.0f}")
    print(f"Profitable movies: {(df_copy['profit'] > 0).sum()} / {len(df_copy)}")
    
    return df_copy


def create_decade_column(df, year_column='year'):
    """
    Create decade categories from year column.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    year_column : str
        Year column name
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with new decade column
    """
    df_copy = df.copy()
    
    # Convert to numeric if needed
    if df_copy[year_column].dtype == 'object':
        df_copy[year_column] = pd.to_numeric(df_copy[year_column], errors='coerce')
    
    df_copy['decade'] = (df_copy[year_column] // 10) * 10
    
    print(f"\nDecades in dataset:")
    print(df_copy['decade'].value_counts().sort_index())
    
    return df_copy


def aggregate_by_company(df, agg_columns=['gross', 'budget'], company_col='company'):
    """
    Aggregate statistics by company.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    agg_columns : list
        Columns to aggregate
    company_col : str
        Company column name
        
    Returns:
    --------
    pd.DataFrame
        Aggregated statistics by company
    """
    # Calculate various aggregations
    agg_dict = {}
    for col in agg_columns:
        if col in df.columns:
            agg_dict[col] = ['sum', 'mean', 'count']
    
    company_stats = df.groupby(company_col).agg(agg_dict)
    
    # Flatten column names
    company_stats.columns = ['_'.join(col).strip() for col in company_stats.columns.values]
    company_stats = company_stats.sort_values(f'{agg_columns[0]}_sum', ascending=False)
    
    print(f"\nCompany statistics calculated for {len(company_stats)} companies")
    
    return company_stats


def aggregate_by_year(df, agg_columns=['gross', 'budget'], year_col='year'):
    """
    Aggregate statistics by year.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    agg_columns : list
        Columns to aggregate
    year_col : str
        Year column name
        
    Returns:
    --------
    pd.DataFrame
        Aggregated statistics by year
    """
    agg_dict = {}
    for col in agg_columns:
        if col in df.columns:
            agg_dict[col] = ['sum', 'mean', 'count']
    
    year_stats = df.groupby(year_col).agg(agg_dict)
    year_stats.columns = ['_'.join(col).strip() for col in year_stats.columns.values]
    
    print(f"\nYear statistics calculated for {len(year_stats)} years")
    
    return year_stats


def apply_all_transformations(df):
    """
    Apply all feature engineering transformations.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame
        Transformed dataframe
    """
    print("\n" + "=" * 80)
    print("APPLYING ALL FEATURE ENGINEERING TRANSFORMATIONS")
    print("=" * 80)
    
    df_transformed = df.copy()
    
    # Extract year if released column exists
    if 'released' in df_transformed.columns:
        df_transformed = extract_year(df_transformed)
    
    # Create profit column
    if 'budget' in df_transformed.columns and 'gross' in df_transformed.columns:
        df_transformed = create_profit_column(df_transformed)
        df_transformed = create_budget_to_gross_ratio(df_transformed)
    
    # Create decade if year exists
    if 'year' in df_transformed.columns:
        df_transformed = create_decade_column(df_transformed)
    
    print("\n" + "=" * 80)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 80)
    
    return df_transformed


if __name__ == "__main__":
    print("Feature Engineering Module - Functions available:")
    print("- extract_year()")
    print("- numerize_categorical()")
    print("- factorize_columns()")
    print("- create_revenue_bins()")
    print("- create_budget_to_gross_ratio()")
    print("- create_profit_column()")
    print("- create_decade_column()")
    print("- aggregate_by_company()")
    print("- aggregate_by_year()")
    print("- apply_all_transformations()")