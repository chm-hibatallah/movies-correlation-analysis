# 🎬 Movies Correlation Analysis

A comprehensive data analysis project exploring correlations between various movie features (budget, ratings, votes, company, etc.) and their box office performance.

## 📊 Project Overview

This project analyzes movie data to identify which features have the strongest correlation with gross earnings. The analysis uses multiple correlation methods (Pearson, Kendall, Spearman) and generates various visualizations to help understand the relationships between movie attributes.

### Key Questions Answered:
- What features correlate most strongly with gross earnings?
- How does budget relate to box office success?
- Do movie scores/ratings predict earnings?
- Which companies generate the most revenue?
- How do different correlation methods compare?

## 📁 Repository Structure

```
movies-correlation-analysis/
├── data/
│   ├── raw/                    # Original datasets (add your movies.csv here)
│   └── processed/              # Cleaned and processed datasets
├── notebooks/
│   ├── 01_data_exploration.ipynb          # Exploratory data analysis
│   ├── 02_correlation_analysis.ipynb      # Correlation analysis
│   └── movies_correlation_project_ORIGINAL.ipynb  # Original notebook
├── src/
│   ├── __init__.py
│   ├── data_processing.py      # Data loading and cleaning functions
│   ├── visualization.py        # Plotting and visualization functions
│   ├── correlation_analysis.py # Correlation calculation functions
│   └── feature_engineering.py  # Feature creation and transformation
├── outputs/
│   ├── figures/                # Generated plots and visualizations
│   └── results/                # CSV files with analysis results
├── requirements.txt            # Python dependencies
├── .gitignore                  # Files to ignore in git
├── README.md                   # This file
└── main.py                     # Main script to run complete analysis
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/chm-hibatallah/movies-correlation-analysis.git
   cd movies-correlation-analysis
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # Mac/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Add your data:**
   - Place your movies dataset (CSV file) in the `data/raw/` folder
   - Name it `movies.csv` or update the path in `main.py`

### Running the Analysis

#### Option 1: Run Complete Analysis Pipeline
```bash
python main.py
```

This will:
- Load and clean the data
- Perform feature engineering
- Generate visualizations
- Calculate correlations
- Save all results to the `outputs/` folder

#### Option 2: Use Jupyter Notebooks
```bash
jupyter notebook
```

Then open:
- `notebooks/01_data_exploration.ipynb` for exploratory analysis
- `notebooks/02_correlation_analysis.ipynb` for correlation analysis

#### Option 3: Use Individual Modules
```python
from src.data_processing import load_data, remove_missing_data
from src.visualization import plot_correlation_heatmap
from src.correlation_analysis import correlation_summary

# Load and clean data
df = load_data('data/raw/movies.csv')
df_clean = remove_missing_data(df)

# Analyze correlations
summary = correlation_summary(df_clean, target='gross')

# Create visualizations
plot_correlation_heatmap(summary['correlation_matrices']['pearson'])
```

## 📈 Key Features

### Data Processing
- **Missing data detection and removal**
- **Duplicate detection**
- **Data type validation**
- **Statistical summaries**

### Feature Engineering
- **Year extraction** from release dates
- **Profit calculation** (gross - budget)
- **Budget-to-gross ratio**
- **Decade categorization**
- **Categorical variable encoding**
- **Company/year aggregations**

### Correlation Analysis
- **Multiple correlation methods**: Pearson, Kendall, Spearman
- **Strong correlation identification** (customizable threshold)
- **Target-specific analysis** (correlations with gross earnings)
- **Method comparison** across different correlation techniques

### Visualizations
- **Scatter plots** (budget vs. gross, score vs. gross)
- **Regression plots** with fitted lines
- **Correlation heatmaps** (numeric and all features)
- **Top companies bar charts**
- **Distribution histograms**

## 📊 Analysis Results

### Key Findings

Based on the analysis, the following features show strong correlation with gross earnings:

1. **Budget** - Strong positive correlation (highest predictor)
2. **Votes** - Strong positive correlation
3. **Company** - Lower correlation than expected

### Correlation Methods Comparison

The analysis uses three correlation methods:

- **Pearson**: Measures linear relationships
- **Kendall**: Measures ordinal associations
- **Spearman**: Measures monotonic relationships

All three methods are calculated and compared for robust analysis.

## 📝 Requirements

### Python Packages

```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
jupyter>=1.0.0
scipy>=1.10.0
```

See `requirements.txt` for complete list.

## 🔧 Module Documentation

### data_processing.py
Functions for loading and cleaning data:
- `load_data()` - Load CSV files
- `check_missing_data()` - Identify missing values
- `remove_missing_data()` - Remove incomplete rows
- `remove_duplicates()` - Remove duplicate entries
- `get_basic_stats()` - Generate statistical summaries

### visualization.py
Functions for creating visualizations:
- `plot_scatter()` - Create scatter plots
- `plot_regression()` - Create regression plots
- `plot_correlation_heatmap()` - Create correlation heatmaps
- `plot_top_companies()` - Create company revenue charts
- `plot_distribution()` - Create histograms

### correlation_analysis.py
Functions for correlation calculations:
- `calculate_correlation()` - Calculate correlation matrices
- `get_strong_correlations()` - Identify strong correlations
- `analyze_target_correlations()` - Analyze specific target
- `compare_correlation_methods()` - Compare different methods
- `correlation_summary()` - Generate complete summary

### feature_engineering.py
Functions for feature creation:
- `extract_year()` - Extract year from dates
- `numerize_categorical()` - Convert categories to numbers
- `create_profit_column()` - Calculate profit
- `create_budget_to_gross_ratio()` - Calculate ROI
- `aggregate_by_company()` - Company-level statistics

## 📂 Output Files

### Generated Figures
- `01_budget_vs_gross_scatter.png` - Budget vs. gross scatter plot
- `02_budget_vs_gross_regression.png` - Budget vs. gross with regression line
- `03_score_vs_gross_regression.png` - Score vs. gross with regression line
- `04_top_companies.png` - Top companies by revenue
- `05_correlation_heatmap_numeric.png` - Numeric features correlation
- `06_correlation_heatmap_all.png` - All features correlation

### Generated Results
- `correlation_matrix_pearson.csv` - Pearson correlation matrix
- `correlation_matrix_all_features.csv` - Full correlation matrix
- `gross_correlations.csv` - Features ranked by correlation with gross
- `company_statistics.csv` - Company-level aggregated statistics
- `movies_cleaned.csv` - Cleaned dataset
- `movies_featured.csv` - Dataset with engineered features

## 🤝 Contributing

Contributions are welcome! Please feel free to:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👤 Author

**chm-hibatallah**

- GitHub: [@chm-hibatallah](https://github.com/chm-hibatallah)
- Repository: [movies-correlation-analysis](https://github.com/chm-hibatallah/movies-correlation-analysis)

## 🙏 Acknowledgments

- Dataset source: [Add your data source here]
- Inspired by data analysis best practices in the data science community

## 📞 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: Make sure to add your movie dataset to `data/raw/movies.csv` before running the analysis!