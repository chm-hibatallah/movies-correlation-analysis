"""
Visualization Module
====================

Functions for creating various plots and visualizations for movie data analysis.
"""

import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import pandas as pd
import numpy as np

# Set default style
plt.style.use('ggplot')


def plot_scatter(df, x_col, y_col, title=None, xlabel=None, ylabel=None, 
                 alpha=0.5, color='blue', figsize=(10, 6), save_path=None):
    """
    Create a scatter plot.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    x_col : str
        Column name for x-axis
    y_col : str
        Column name for y-axis
    title : str, optional
        Plot title
    xlabel : str, optional
        X-axis label
    ylabel : str, optional
        Y-axis label
    alpha : float
        Transparency of points
    color : str
        Color of points
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save the figure
        
    Returns:
    --------
    matplotlib.figure.Figure
        The created figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.scatter(x=df[x_col], y=df[y_col], alpha=alpha, color=color)
    
    # Set labels and title
    ax.set_xlabel(xlabel if xlabel else x_col)
    ax.set_ylabel(ylabel if ylabel else y_col)
    
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f'{y_col} vs {x_col}')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def plot_regression(df, x_col, y_col, title=None, xlabel=None, ylabel=None,
                    scatter_color='red', line_color='blue', figsize=(10, 6), 
                    save_path=None):
    """
    Create a regression plot with scatter points and fitted line.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    x_col : str
        Column name for x-axis
    y_col : str
        Column name for y-axis
    title : str, optional
        Plot title
    xlabel : str, optional
        X-axis label
    ylabel : str, optional
        Y-axis label
    scatter_color : str
        Color for scatter points
    line_color : str
        Color for regression line
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save the figure
        
    Returns:
    --------
    matplotlib.figure.Figure
        The created figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.regplot(x=x_col, y=y_col, data=df, 
                scatter_kws={"color": scatter_color},
                line_kws={"color": line_color},
                ax=ax)
    
    # Set labels and title
    ax.set_xlabel(xlabel if xlabel else x_col)
    ax.set_ylabel(ylabel if ylabel else y_col)
    
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f'{y_col} vs {x_col} (with regression line)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def plot_correlation_heatmap(correlation_matrix, title='Correlation Matrix',
                             figsize=(12, 10), annot=True, cmap='coolwarm',
                             save_path=None):
    """
    Create a heatmap of the correlation matrix.
    
    Parameters:
    -----------
    correlation_matrix : pd.DataFrame
        Correlation matrix to visualize
    title : str
        Plot title
    figsize : tuple
        Figure size
    annot : bool
        Whether to annotate cells with values
    cmap : str
        Color map
    save_path : str, optional
        Path to save the figure
        
    Returns:
    --------
    matplotlib.figure.Figure
        The created figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(correlation_matrix, annot=annot, fmt='.2f', cmap=cmap,
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                ax=ax)
    
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel('Movie Features', fontsize=12)
    ax.set_ylabel('Movie Features', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def plot_top_companies(df, top_n=15, figsize=(12, 8), save_path=None):
    """
    Plot top companies by gross revenue.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with 'company' and 'gross' columns
    top_n : int
        Number of top companies to display
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save the figure
        
    Returns:
    --------
    matplotlib.figure.Figure
        The created figure
    """
    # Calculate gross sum by company
    company_gross = df.groupby('company')[['gross']].sum()
    company_gross_sorted = company_gross.sort_values('gross', ascending=False)[:top_n]
    company_gross_sorted = company_gross_sorted['gross'].astype('int64')
    
    # Create bar plot
    fig, ax = plt.subplots(figsize=figsize)
    
    company_gross_sorted.plot(kind='barh', ax=ax, color='steelblue')
    
    ax.set_title(f'Top {top_n} Companies by Gross Revenue', fontsize=16, pad=20)
    ax.set_xlabel('Gross Revenue ($)', fontsize=12)
    ax.set_ylabel('Company', fontsize=12)
    
    # Format y-axis labels
    ax.invert_yaxis()  # Highest at top
    
    # Add value labels on bars
    for i, v in enumerate(company_gross_sorted.values):
        ax.text(v, i, f' ${v:,.0f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def plot_distribution(df, column, bins=30, title=None, xlabel=None,
                     color='steelblue', figsize=(10, 6), save_path=None):
    """
    Plot distribution histogram for a column.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    column : str
        Column name to plot
    bins : int
        Number of bins for histogram
    title : str, optional
        Plot title
    xlabel : str, optional
        X-axis label
    color : str
        Color of bars
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save the figure
        
    Returns:
    --------
    matplotlib.figure.Figure
        The created figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.hist(df[column].dropna(), bins=bins, color=color, edgecolor='black', alpha=0.7)
    
    ax.set_xlabel(xlabel if xlabel else column)
    ax.set_ylabel('Frequency')
    
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f'Distribution of {column}')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def create_multiple_plots(df, plot_configs, save_dir=None):
    """
    Create multiple plots based on configurations.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    plot_configs : list of dict
        List of plot configurations, each containing:
        - type: 'scatter', 'regression', 'heatmap', etc.
        - params: dictionary of parameters for the plot
    save_dir : str, optional
        Directory to save plots
        
    Returns:
    --------
    list
        List of created figures
    """
    figures = []
    
    for i, config in enumerate(plot_configs):
        plot_type = config.get('type')
        params = config.get('params', {})
        
        if save_dir:
            params['save_path'] = f"{save_dir}/plot_{i+1}_{plot_type}.png"
        
        if plot_type == 'scatter':
            fig = plot_scatter(df, **params)
        elif plot_type == 'regression':
            fig = plot_regression(df, **params)
        elif plot_type == 'heatmap':
            fig = plot_correlation_heatmap(**params)
        elif plot_type == 'distribution':
            fig = plot_distribution(df, **params)
        else:
            print(f"Unknown plot type: {plot_type}")
            continue
        
        figures.append(fig)
    
    return figures


if __name__ == "__main__":
    print("Visualization Module - Functions available:")
    print("- plot_scatter()")
    print("- plot_regression()")
    print("- plot_correlation_heatmap()")
    print("- plot_top_companies()")
    print("- plot_distribution()")
    print("- create_multiple_plots()")