# SMA AI Standardisation Prototype

## Overview
A proof-of-concept analytical pipeline demonstrating how machine learning
can solve the data standardisation problem in Australia's Separately Managed
Accounts (SMA) sector. Built as supporting research for a PhD application to
UNSW Business School under the supervision of Professor Jerry Parwada.

The SMA sector manages over AUD 130 billion in assets across thousands of
portfolios. A core problem is that portfolio names, fund types, and fee
structures are reported inconsistently across platforms - making comparison,
regulation, and investor decision-making unnecessarily difficult.
This pipeline demonstrates that ML can detect, standardise, and classify
these inconsistencies at scale with over 99% accuracy.

## Research Question
Can machine learning automate the standardisation and classification of
SMA portfolio data - and quantify the incremental value over current
industry practice?

## Dataset
| Property           | Detail                              |
|--------------------|-------------------------------------|
| Training records   | 10,000 SMA portfolios               |
| Validation records | 2,500 SMA portfolios (unseen)       |
| Features           | 14 portfolio characteristics        |
| Fund types         | 7 categories                        |
| Source             | Synthetic dataset modelled on       |
|                    | real Australian SMA market data     |

## Pipeline Architecture
The project is structured as five sequential analytical modules.

### Module 1 - Data Cleaning and Standardisation
Cleans 10,000 raw SMA records including:
- Inconsistent portfolio naming conventions
- Mixed fee formats (%, bps, decimal fractions)
- Missing values with median and mode imputation
- Allocation sum validation flags
- Magnitude error detection for fee and return columns

Output: 9,696 clean records ready for modelling.

### Module 2 - TF-IDF Portfolio Name Clustering
Addresses the core naming inconsistency problem:
- Character n-gram TF-IDF vectorisation (3-5 grams)
- K-Means clustering with elbow and silhouette methods
- Optimal K=8 clusters discovered from data
- t-SNE 2D semantic map for visual validation

Finding: The algorithm correctly grouped variant names
such as Blanced Income Portfolio, Bal Income SMA, and BALANCED INCOME
into the same semantic cluster without manual rules.

### Module 3 - XGBoost Fund Type Classifier
Classifies portfolios into their true fund type using
14 quantitative features:
- Asset allocation breakdown (6 columns)
- Fee structure (management fee, performance fee)
- Portfolio characteristics (holdings, turnover, AUM)
- Performance metrics (1yr return, volatility, Sharpe ratio)

### Module 4 - Performance Regression
Tests whether SMA characteristics predict future returns:
- Linear Regression vs XGBoost Regressor
- Three targets: Sharpe Ratio, 1yr Return, 3yr Annualised Return
- Correlation analysis: fee effect, turnover effect, concentration effect

### Module 5 - Model Validation and Stress Testing
Validates the classifier on fully unseen data:
- Clean validation: 100% accuracy on 2,500 unseen records
- Stress test: Gaussian noise added to all allocation,
  return, and fee columns to simulate real-world messiness
- Baseline comparison: ML vs random guessing vs status quo

## Key Results

### Classification Performance
| Metric              | Internal Test | Validation | Stress Test |
|---------------------|---------------|------------|-------------|
| Accuracy            | 99.0%         | 100.0%     | 80.5%       |
| Precision (macro)   | 99.1%         | 100.0%     | 85.0%       |
| Recall (macro)      | 98.7%         | 100.0%     | 79.0%       |
| F1 Score (macro)    | 98.9%         | 100.0%     | 80.8%       |
| 5-Fold CV Accuracy  | 99.3%         | --         | --          |

### ML vs Status Quo (Stress Test Conditions)
| Approach                  | Accuracy |
|---------------------------|----------|
| Random guessing           | 16.2%    |
| Default to most common    | 29.0%    |
| XGBoost (this model)      | 80.5%    |
| Improvement over baseline | +50.6%   |

### Misclassification Detection
| Metric                    | Value                                          |
|---------------------------|------------------------------------------------|
| Total funds analysed      | 9,696                                          |
| Correctly classified      | 99.8%                                          |
| High-confidence mislabels | 20                                             |
| Most problematic category | Property funds behaving like Australian Equity |

### Performance Regression Findings
| Target                   | Linear R2 | XGBoost R2 | Winner            |
|--------------------------|-----------|------------|-------------------|
| Sharpe Ratio             | 0.063     | -0.002     | Linear Regression |
| 1-Year Return            | 0.013     | -0.065     | Linear Regression |
| 3-Year Annualised Return | 0.016     | -0.111     | Linear Regression |

Finding: SMA structural characteristics have very low predictive power
over future returns. This is consistent with efficient market theory and
suggests return prediction requires richer data sources beyond static
portfolio characteristics.

## Research Implications
This pipeline directly addresses three core problems in the SMA sector:

1. NAMING INCONSISTENCY - Portfolio names for the same strategy vary
   wildly across platforms. TF-IDF clustering groups them automatically
   without manual mapping rules.

2. MISCLASSIFICATION - Providers label funds inconsistently. The XGBoost
   classifier identifies 20 high-confidence mislabels in 9,696 records,
   including Property funds with equity-like risk profiles.

3. BENCHMARKING FAILURE - Without standardised classification, comparing
   performance across platforms is unreliable. This pipeline creates the
   foundation for consistent, automated benchmarking.

## Project Structure
    SMA-AI-Standardisation-Prototype/
        notebooks/
            sma_standardisation_pipeline.ipynb
        data/
            sma_dataset_10k.csv
            sma_dataset_10k_cleaned.csv
            sma_validation_dataset.xlsx
        results/
            sma_classification_results.csv
            validation_per_fundtype_comparison.csv
        figures/
            elbow_silhouette.png
            tsne_after_clustering.png
            cluster_heatmap.png
            confusion_matrix_counts.png
            confusion_matrix_percent.png
            precision_vs_recall.png
            feature_importance_xgb.png
            fee_vs_performance.png
            ml_vs_baseline.png
            stress_test_confusion_matrix.png
            validation_confusion_matrices.png
            validation_metric_comparison.png

## Technology Stack
| Library       | Purpose                              |
|---------------|--------------------------------------|
| pandas        | Data loading, cleaning, manipulation |
| numpy         | Numerical computation                |
| scikit-learn  | TF-IDF, K-Means, scaling, metrics    |
| xgboost       | Classification and regression        |
| matplotlib    | All charts and visualisations        |
| seaborn       | Heatmaps and confusion matrices      |
| scipy         | Statistical analysis                 |

## How to Run
1. Clone this repository
2. Upload the data files to your Google Drive under Colab_Notebooks/
3. Open the notebook in Google Colab
4. Run all cells in order

All dependencies are pre-installed in Google Colab.

## PhD Research Context
This prototype was developed as a proof-of-concept supporting a PhD
application to UNSW Business School under the proposed supervision of
Professor Jerry Parwada, whose research focuses on fund management,
investor behaviour, and financial market structure.

The proposed PhD investigates AI-driven data standardisation in
Australia's Separately Managed Accounts sector - specifically:
- Project A: Automated portfolio name standardisation at scale
- Project B: ML-driven fund type classification and mislabel detection
- Project C: Performance attribution under standardised benchmarks

This pipeline demonstrates technical feasibility across all three projects
and establishes the research baseline for the full doctoral study.

## Author
Moses | MO_Equity Fund | NGX AMEBO Research
NYSC Corps Member - KPMG Deal Advisory, Lagos, Nigeria
ACA Candidate (ICAN) | FinTree Co-Founder
Valedictorian, University of Calabar (First Class, Accounting)

## License
MIT
