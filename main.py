"""
Movies Correlation Analysis - Main Script
==========================================

This script runs the complete analysis pipeline.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

# Import custom modules
from src.data_processing import (
    load_data, check_missing_data, remove_missing_data,
    remove_duplicates, get_basic_stats, save_processed_data
)
from src.feature_engineering import (
    extract_year, apply_all_transformations, numerize_categorical,
    aggregate_by_company
)
from src.correlation_analysis import (
    correlation_summary, save_correlation_results
)
from src.visualization import (
    plot_scatter, plot_regression, plot_correlation_heatmap,
    plot_top_companies
)


def setup_directories():
    """Create necessary directories if they don't exist."""
    directories = [
        'data/raw',
        'data/processed',
        'outputs/figures',
        'outputs/results'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✓ Directories setup complete")


def main():
    """Run the complete analysis pipeline."""
    
    print("\n" + "=" * 80)
    print("MOVIES CORRELATION ANALYSIS - COMPLETE PIPELINE")
    print("=" * 80)
    
    # Setup directories
    setup_directories()
    
    # ============================================================================
    # STEP 1: LOAD DATA
    # ============================================================================
    print("\n" + "-" * 80)
    print("STEP 1: LOADING DATA")
    print("-" * 80)
    
    # Update this path to your actual data file
    data_path = 'data/raw/movies.csv'
    
    if not os.path.exists(data_path):
        print(f"\n❌ ERROR: Data file not found at {data_path}")
        print("\nPlease:")
        print("1. Add your movies CSV file to the 'data/raw/' folder")
        print("2. Update the 'data_path' variable in this script if needed")
        print("3. Run this script again")
        return
    
    df = load_data(data_path)
    
    if df is None:
        return
    
    print(f"\n✓ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    
    # ============================================================================
    # STEP 2: DATA CLEANING
    # ============================================================================
    print("\n" + "-" * 80)
    print("STEP 2: DATA CLEANING")
    print("-" * 80)
    
    # Check missing data
    print("\nChecking for missing data...")
    missing_data = check_missing_data(df)
    
    # Remove missing data
    print("\nRemoving rows with missing data...")
    df_clean = remove_missing_data(df)
    
    # Remove duplicates
    print("\nRemoving duplicates...")
    df_clean = remove_duplicates(df_clean)
    
    print(f"\n✓ Data cleaning complete: {df_clean.shape[0]} rows remaining")
    
    # Save cleaned data
    save_processed_data(df_clean, 'data/processed/movies_cleaned.csv')
    
    # ============================================================================
    # STEP 3: FEATURE ENGINEERING
    # ============================================================================
    print("\n" + "-" * 80)
    print("STEP 3: FEATURE ENGINEERING")
    print("-" * 80)
    
    df_featured = apply_all_transformations(df_clean)
    
    print(f"\n✓ Feature engineering complete")
    print(f"New columns: {[col for col in df_featured.columns if col not in df_clean.columns]}")
    
    # Save featured data
    save_processed_data(df_featured, 'data/processed/movies_featured.csv')
    
    # ============================================================================
    # STEP 4: EXPLORATORY VISUALIZATIONS
    # ============================================================================
    print("\n" + "-" * 80)
    print("STEP 4: EXPLORATORY VISUALIZATIONS")
    print("-" * 80)
    
    # Budget vs Gross scatter plot
    print("\nCreating Budget vs Gross scatter plot...")
    plot_scatter(
        df_featured, 
        x_col='budget', 
        y_col='gross',
        title='Budget vs Gross Earnings',
        xlabel='Budget for Film ($)',
        ylabel='Gross Earnings ($)',
        save_path='outputs/figures/01_budget_vs_gross_scatter.png'
    )
    
    # Budget vs Gross regression plot
    print("\nCreating Budget vs Gross regression plot...")
    plot_regression(
        df_featured,
        x_col='budget',
        y_col='gross',
        title='Budget vs Gross Earnings (with Regression)',
        xlabel='Budget ($)',
        ylabel='Gross Earnings ($)',
        save_path='outputs/figures/02_budget_vs_gross_regression.png'
    )
    
    # Score vs Gross regression plot
    if 'score' in df_featured.columns:
        print("\nCreating Score vs Gross regression plot...")
        plot_regression(
            df_featured,
            x_col='score',
            y_col='gross',
            title='Movie Score vs Gross Earnings',
            xlabel='Movie Score',
            ylabel='Gross Earnings ($)',
            save_path='outputs/figures/03_score_vs_gross_regression.png'
        )
    
    # Top companies plot
    if 'company' in df_featured.columns:
        print("\nCreating Top Companies plot...")
        plot_top_companies(
            df_featured,
            top_n=15,
            save_path='outputs/figures/04_top_companies.png'
        )
    
    print("\n✓ Exploratory visualizations complete")
    
    # ============================================================================
    # STEP 5: CORRELATION ANALYSIS (NUMERIC ONLY)
    # ============================================================================
    print("\n" + "-" * 80)
    print("STEP 5: CORRELATION ANALYSIS (NUMERIC FEATURES)")
    print("-" * 80)
    
    # Get numeric columns only
    numeric_df = df_featured.select_dtypes(include=[np.number])
    
    # Run correlation summary
    corr_summary = correlation_summary(numeric_df, target='gross', threshold=0.3)
    
    # Save correlation matrices
    save_correlation_results(
        corr_summary['correlation_matrices']['pearson'],
        'outputs/results/correlation_matrix_pearson.csv'
    )
    
    # Plot correlation heatmap for numeric features
    print("\nCreating correlation heatmap (numeric features)...")
    plot_correlation_heatmap(
        corr_summary['correlation_matrices']['pearson'],
        title='Correlation Matrix - Numeric Features',
        save_path='outputs/figures/05_correlation_heatmap_numeric.png'
    )
    
    print("\n✓ Numeric correlation analysis complete")
    
    # ============================================================================
    # STEP 6: CORRELATION ANALYSIS (ALL FEATURES - NUMERIZED)
    # ============================================================================
    print("\n" + "-" * 80)
    print("STEP 6: CORRELATION ANALYSIS (ALL FEATURES - NUMERIZED)")
    print("-" * 80)
    
    # Numerize all categorical columns
    df_numerized = numerize_categorical(df_featured)
    
    # Calculate correlation
    corr_all = df_numerized.corr(method='pearson')
    
    # Plot correlation heatmap for all features
    print("\nCreating correlation heatmap (all features)...")
    plot_correlation_heatmap(
        corr_all,
        title='Correlation Matrix - All Features (Numerized)',
        save_path='outputs/figures/06_correlation_heatmap_all.png'
    )
    
    # Save numerized correlation
    save_correlation_results(corr_all, 'outputs/results/correlation_matrix_all_features.csv')
    
    # Analyze correlations with gross
    if 'gross' in corr_all.columns:
        gross_corr = corr_all['gross'].drop('gross').abs().sort_values(ascending=False)
        
        print("\nTop 10 features correlated with Gross Earnings:")
        print("=" * 60)
        for feature, corr_val in gross_corr.head(10).items():
            actual_corr = corr_all.loc[feature, 'gross']
            print(f"{feature:25s}: {actual_corr:7.4f} (|r| = {corr_val:.4f})")
        
        # Save to CSV
        gross_corr_df = pd.DataFrame({
            'feature': gross_corr.index,
            'correlation': corr_all['gross'][gross_corr.index].values,
            'abs_correlation': gross_corr.values
        })
        gross_corr_df.to_csv('outputs/results/gross_correlations.csv', index=False)
    
    print("\n✓ Full correlation analysis complete")
    
    # ============================================================================
    # STEP 7: COMPANY ANALYSIS
    # ============================================================================
    print("\n" + "-" * 80)
    print("STEP 7: COMPANY ANALYSIS")
    print("-" * 80)
    
    if 'company' in df_featured.columns:
        company_stats = aggregate_by_company(df_featured)
        
        # Save company statistics
        company_stats.to_csv('outputs/results/company_statistics.csv')
        print("\n✓ Company statistics saved to outputs/results/company_statistics.csv")
    
    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE! 🎉")
    print("=" * 80)
    
    print("\nKey Findings:")
    print("-" * 80)
    
    if 'gross' in corr_all.columns:
        top_features = gross_corr.head(3)
        print("\nTop 3 features correlated with Gross Earnings:")
        for i, (feature, abs_corr) in enumerate(top_features.items(), 1):
            actual_corr = corr_all.loc[feature, 'gross']
            print(f"  {i}. {feature}: r = {actual_corr:.4f}")
    
    print("\nOutput Files Generated:")
    print("-" * 80)
    print("Data:")
    print("  • data/processed/movies_cleaned.csv")
    print("  • data/processed/movies_featured.csv")
    print("\nFigures:")
    print("  • outputs/figures/01_budget_vs_gross_scatter.png")
    print("  • outputs/figures/02_budget_vs_gross_regression.png")
    print("  • outputs/figures/03_score_vs_gross_regression.png")
    print("  • outputs/figures/04_top_companies.png")
    print("  • outputs/figures/05_correlation_heatmap_numeric.png")
    print("  • outputs/figures/06_correlation_heatmap_all.png")
    print("\nResults:")
    print("  • outputs/results/correlation_matrix_pearson.csv")
    print("  • outputs/results/correlation_matrix_all_features.csv")
    print("  • outputs/results/gross_correlations.csv")
    print("  • outputs/results/company_statistics.csv")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()