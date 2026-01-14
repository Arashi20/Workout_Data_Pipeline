# Workout Data Analysis Pipeline

**An end-to-end data pipeline demonstrating best practices in data engineering, analysis, and machine learning.**

> 💡 **Portfolio Project:** This project showcases production-grade code structure, testing, and documentation for a complete ML pipeline. Built to demonstrate skills in data engineering, feature engineering, and predictive modeling for professional roles.

---

## 📋 Project Overview

This project implements a complete data science workflow using 2.5 years of personal workout data from StrengthLog. It demonstrates the full pipeline from raw data ingestion through feature engineering to predictive modeling, with emphasis on code quality, modularity, and testing.

### Learning Objectives
- 🏗️ **Data Engineering:** Build modular, testable data pipelines with proper logging and error handling
- 📊 **Data Analysis:** Perform exploratory analysis to understand patterns and derive insights
- 🤖 **Data Science:** Develop and evaluate multiple ML models for performance prediction
- 💻 **Software Engineering:** Apply industry best practices (testing, documentation, config management)

### What Makes This "Production-Grade"
- ✅ Modular architecture with separation of concerns
- ✅ Configuration-driven design (no hardcoded paths)
- ✅ Comprehensive logging and error handling
- ✅ Unit tests with edge case coverage
- ✅ Type hints and docstrings throughout
- ✅ CLI interface for automation
- ✅ Reproducible results

---

## 🏗️ Project Architecture

```
Workout_Data_Analysis/
├── strength_analysis.py          # Main pipeline orchestrator
├── config/
│   └── config.py                 # Configuration & settings
├── src/
│   ├── data_processing.py        # Data cleaning module
│   ├── feature_engineering.py    # Feature creation
│   └── utils.py                  # Helper functions
├── Data/
│   ├── raw/                      # Original workout logs
│   ├── processed/                # Cleaned datasets
│   └── features/                 # Generated visualizations
├── Notebooks/
│   ├── Data_Cleaning.ipynb       # Interactive cleaning
│   ├── EDA.ipynb                 # Exploratory analysis
│   └── Predictive_Modeling.ipynb # ML models
└── tests/
    └── test_data_processing.py   # Unit tests
```

---

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline

**Complete Pipeline (Recommended for first run):**
```bash
python strength_analysis.py --mode all
```

**Individual Stages:**
```bash
# Data cleaning only
python strength_analysis.py --mode clean

# Feature engineering only (requires cleaned data)
python strength_analysis.py --mode features

# Analysis & reporting only
python strength_analysis.py --mode analyze
```

**Custom Input/Output:**
```bash
python strength_analysis.py --mode all --input path/to/raw_data.csv --output path/to/output.csv
```

---

## 📊 Pipeline Stages

### Stage 1: Data Cleaning
- Convert Unix timestamps to datetime
- Handle missing values (form, sleep, stress, calories)
- Remove outliers and invalid entries
- Create workout session identifiers
- Calculate derived metrics (volume, 1RM estimates)

**Output:** `Data/processed/cleaned_workout_data_sets.csv`

### Stage 2: Feature Engineering
- **Rolling features:** 7/14/30-day averages (weight, volume, intensity)
- **Progression features:** Weight changes, PR tracking, plateau detection
- **Fatigue indicators:** Workout frequency, volume accumulation
- **Temporal features:** Day/week patterns, time of day

**Output:** `Data/processed/workout_data_with_features.csv`

### Stage 3: Analysis & Reporting
- Summary statistics (sets, sessions, volume)
- Top exercises by frequency
- Data dictionary generation
- Export reports (JSON, Markdown)

**Outputs:** 
- `Data/processed/summary_statistics.json`
- `Data/processed/Data_Dictionary.md`

---

## 🤖 Predictive Models

### Model 1: Weight Prediction for Specific Exercise
Predicts lifting weight based on training history and context.
- **Algorithms:** Random Forest, Gradient Boosting, Ridge, Lasso, Linear
- **Best Performance:** Random Forest (MAE: 2-3 kg)

### Model 2: Workout Volume Prediction
Forecasts total training volume per session.
- **Algorithm:** Random Forest Regressor
- **Features:** Recent volume trends, fatigue indicators

### Model 3: Weight Progression Forecast
6-month focused model for high-intensity training progression.
- **Features:** Intensity metrics (weight/rep), relative intensity
- **Scenarios:** Conservative, Moderate, Aggressive projections

### Model 4: Multi-Exercise Analysis (Working Sets Only)
Analyzes top 5 exercises with warmup sets filtered out.
- **Simplified models** to reduce overfitting
- **Ridge regularization** (α=10) and shallow RF (depth=5)

---

## 📈 Key Features

- ✅ **Modular design:** Reusable components for each pipeline stage
- ✅ **Configuration-driven:** All settings in `config/config.py`
- ✅ **Logging:** Comprehensive logging for debugging
- ✅ **Testing:** Unit tests for core functions
- ✅ **Documentation:** Inline comments and docstrings
- ✅ **Visualization:** Automated chart generation
- ✅ **Scalable:** Easy to extend with new features/models

---

## 🛠️ Technologies Used

- **Python 3.11+**
- **Data Processing:** pandas, numpy
- **Machine Learning:** scikit-learn
- **Visualization:** matplotlib, seaborn
- **Notebooks:** Jupyter

---

## 📁 Data Sources

- **Raw Data:** StrengthLog app export (CSV format)
- **Time Range:** 2024-01-10 to 2026-01-06 (2+ years)
- **Total Sets:** 5,489 sets across 326 sessions
- **Exercises:** 94 unique exercises tracked

---

## 🧪 Running Tests

```bash
# Run all tests
python tests/test_data_processing.py

# Or use unittest
python -m unittest discover tests
```

---

## 📝 Usage Examples

### Python API

```python
from src.data_processing import clean_workout_data
from src.feature_engineering import create_all_features

# Clean raw data
df_cleaned, validation = clean_workout_data(
    'Data/raw/Workout_Data.csv',
    'Data/processed/cleaned.csv'
)

# Create features
df_featured = create_all_features(df_cleaned)
```

### Interactive Analysis

```bash
# Launch Jupyter
jupyter notebook

# Open notebooks in order:
# 1. Data_Cleaning.ipynb
# 2. EDA.ipynb  
# 3. Predictive_Modeling.ipynb
```

---

## 📊 Results Summary

| Metric | Value |
|--------|-------|
| Total Sets | 5,489 |
| Total Sessions | 326 |
| Unique Exercises | 94 |
| Date Range | 2024-01-10 to 2026-01-06 |
| Best Model MAE | 2.1 kg (Weight Prediction) |
| Features Created | 30+ engineered features |

---

## 🏢 Production vs. Portfolio Project

### ✅ What's Implemented (Industry Best Practices)
- **Modular architecture** - Separate concerns (cleaning, features, utils)
- **Configuration management** - All settings centralized in config.py
- **Logging** - Comprehensive logging throughout pipeline
- **Testing** - Unit tests with 10 test cases covering edge cases
- **Documentation** - Docstrings, comments, and detailed README
- **CLI interface** - Scriptable execution with argument parsing
- **Error handling** - Graceful failures with informative messages
- **Data validation** - Quality checks at each pipeline stage

### 🚀 What Real Companies Add (Next Steps)
**Orchestration:**
- Airflow/Prefect/Dagster for scheduling and dependency management
- DAGs for complex workflow orchestration

**Infrastructure:**
- Containerization (Docker/Kubernetes)
- Cloud deployment (AWS/GCP/Azure)
- Database integration (PostgreSQL/BigQuery/Snowflake)
- Object storage (S3/GCS/Azure Blob)

**Advanced Monitoring:**
- Data quality frameworks (Great Expectations, Soda)
- Application monitoring (DataDog, Prometheus)
- Alerting and incident response
- Data lineage tracking (Amundsen, DataHub)

**CI/CD:**
- Automated testing on every commit
- Code quality checks (black, mypy, pylint)
- Automated deployments to staging/production
- Version control for models (MLflow, Weights & Biases)

**Scale & Security:**
- Distributed computing (Spark, Dask) for large datasets
- Secrets management (AWS Secrets Manager, Vault)
- Access controls and data governance
- Multi-environment setup (dev/staging/prod)

### 💡 Project Scope
This project demonstrates **70% of a mid-level data engineering pipeline** - perfect for portfolio/learning purposes. The missing 30% (orchestration, cloud deployment, scale) can be added based on specific use cases and is typically learned on the job.

---

## 🎯 Skills Demonstrated

**Data Engineering:**
- ETL pipeline design and implementation
- Data cleaning and transformation
- Feature engineering with rolling windows and lag features
- Data quality validation

**Software Engineering:**
- Object-oriented and functional programming
- Modular code design
- Unit testing and TDD principles
- Configuration management
- Logging and error handling

**Data Science:**
- Exploratory data analysis
- Feature engineering for ML
- Multiple regression algorithms
- Model evaluation and validation
- Handling overfitting (regularization, model simplification)

**Tools & Technologies:**
- Python (pandas, numpy, scikit-learn)
- Version control ready (Git)
- Command-line interfaces (argparse)
- Jupyter notebooks for interactive analysis

---

## 📚 Project Structure Explained

```
strength_analysis.py    # Entry point - orchestrates entire pipeline
├── config/
│   └── config.py      # Single source of truth for all settings
├── src/
│   ├── data_processing.py      # Data cleaning logic (extracted from notebooks)
│   ├── feature_engineering.py  # Advanced feature creation
│   └── utils.py               # Reusable helper functions
├── tests/
│   └── test_data_processing.py # Automated tests (10 test cases)
├── Notebooks/         # Interactive exploration & model development
└── Data/
    ├── raw/          # Immutable source data
    └── processed/    # Transformed datasets & artifacts
```

**Design Principles Applied:**
- **DRY (Don't Repeat Yourself)** - Reusable functions
- **Separation of Concerns** - Each module has single responsibility
- **Configuration over Code** - Settings externalized
- **Fail Fast** - Early validation and clear error messages

---

## 🔮 Future Enhancements

**Short-term (Portfolio Extensions):**
- [ ] Add Airflow DAG for scheduling
- [ ] Dockerize the application
- [ ] CI/CD with GitHub Actions
- [ ] Interactive dashboard (Streamlit/Dash)
- [ ] PostgreSQL integration

**Medium-term (Learning Goals):**
- [ ] Deploy to AWS/GCP
- [ ] Add Great Expectations for data quality
- [ ] Implement MLflow for experiment tracking
- [ ] Real-time data ingestion from API
- [ ] A/B testing framework

**Long-term (Advanced Features):**
- [ ] Time series models (LSTM, Prophet)
- [ ] Injury risk prediction

---

## 🤝 Contributing

This is a personal learning project, but feedback and suggestions are welcome! Feel free to:
- Open issues for bugs or suggestions
- Fork and experiment with your own data
- Reach out with questions about implementation

---

## 📄 License

This project is open source and available for educational purposes.

---

## 👤 Author

**Arash**  
*Building AI engineering and ML skills through hands-on projects*

---

## 🙏 Acknowledgments

- **StrengthLog** - Excellent workout tracking app with data export
- **scikit-learn** - Comprehensive ML library
- **pandas** - Data manipulation powerhouse


