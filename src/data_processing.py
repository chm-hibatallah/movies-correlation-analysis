"""
Data Processing Module
======================

Functions for loading, cleaning, and preprocessing movie data.
"""

import pandas as pd
import numpy as np


def load_data(filepath):
    """
    Load movie data from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
        
    Returns:
    --------
    pd.DataFrame
        Loaded dataframe
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None
    except Exception as e:
        print(f"Error loading data: {e}")
        return None


def check_missing_data(df, verbose=True):
    """
    Check for missing data in the dataframe.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    verbose : bool
        Print missing data statistics
        
    Returns:
    --------
    dict
        Dictionary with column names and percentage of missing values
    """
    missing_data = {}
    
    for col in df.columns:
        pct_missing = np.mean(df[col].isnull())
        missing_data[col] = round(pct_missing * 100, 2)
        
        if verbose:
            print(f'{col} - {missing_data[col]}%')
    
    return missing_data


def remove_missing_data(df):
    """
    Remove rows with missing data.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame
        Cleaned dataframe without missing values
    """
    rows_before = df.shape[0]
    df_cleaned = df.dropna()
    rows_after = df_cleaned.shape[0]
    
    print(f"Rows before: {rows_before}")
    print(f"Rows after: {rows_after}")
    print(f"Rows removed: {rows_before - rows_after}")
    
    return df_cleaned


def check_data_types(df):
    """
    Display data types of all columns.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.Series
        Data types of each column
    """
    print("Data types:")
    print("-" * 40)
    print(df.dtypes)
    return df.dtypes


def remove_duplicates(df, subset=None):
    """
    Remove duplicate rows from dataframe.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    subset : list, optional
        Columns to consider for identifying duplicates
        
    Returns:
    --------
    pd.DataFrame
        Dataframe without duplicates
    """
    rows_before = df.shape[0]
    df_no_dupes = df.drop_duplicates(subset=subset)
    rows_after = df_no_dupes.shape[0]
    
    print(f"Rows before: {rows_before}")
    print(f"Rows after: {rows_after}")
    print(f"Duplicates removed: {rows_before - rows_after}")
    
    return df_no_dupes


def get_basic_stats(df):
    """
    Get basic statistics about the dataframe.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame
        Statistical summary
    """
    print("Basic Statistics:")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nDescriptive statistics:\n{df.describe()}")
    
    return df.describe()


def sort_by_column(df, column, ascending=False):
    """
    Sort dataframe by specified column.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    column : str
        Column name to sort by
    ascending : bool
        Sort order
        
    Returns:
    --------
    pd.DataFrame
        Sorted dataframe
    """
    return df.sort_values(by=[column], ascending=ascending)


def get_unique_values(df, column):
    """
    Get unique values from a column.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    column : str
        Column name
        
    Returns:
    --------
    pd.Series
        Unique values sorted
    """
    unique_vals = df[column].drop_duplicates().sort_values(ascending=False)
    print(f"Number of unique values in '{column}': {len(unique_vals)}")
    return unique_vals


def save_processed_data(df, filepath):
    """
    Save processed dataframe to CSV.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe to save
    filepath : str
        Output file path
    """
    try:
        df.to_csv(filepath, index=False)
        print(f"Data saved successfully to {filepath}")
    except Exception as e:
        print(f"Error saving data: {e}")


if __name__ == "__main__":
    # Example usage
    print("Data Processing Module - Functions available:")
    print("- load_data()")
    print("- check_missing_data()")
    print("- remove_missing_data()")
    print("- check_data_types()")
    print("- remove_duplicates()")
    print("- get_basic_stats()")
    print("- sort_by_column()")
    print("- get_unique_values()")
    print("- save_processed_data()")