# Heart Crop-Recommendation-System
# Day 1-5 AI/ML Classification 

Crop Recommendation System 🌱

Project Overview

The Crop Recommendation System is a Machine Learning project that recommends the most suitable crop to grow based on soil nutrients and environmental conditions. It helps farmers choose crops by analyzing soil and weather-related parameters.

Problem Statement

Recommend the best crop to grow based on soil nutrients, pH, rainfall, humidity, and temperature.

Dataset

- Dataset: Crop Recommendation Dataset
- Source: Kaggle

Tools and Technologies

- Python
- Pandas
- Scikit-learn
- Random Forest
- Naive Bayes
- Streamlit

Project Type

- Task: Classification

Target Variable

- Best suitable crop to grow.

Features

- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- pH
- Humidity
- Temperature
- Rainfall

Data Analysis

- Numerical analysis of the dataset.
- Analysis of soil nutrients and environmental conditions.

Machine Learning

Machine Learning classification algorithms are used to predict the most suitable crop based on the input parameters.

Algorithms

- Random Forest Classifier
- Naive Bayes Classifier

User

- Farmers

Expected Outcome

The system recommends the most suitable crop to grow based on the given soil and environmental conditions, helping farmers make better crop selection decisions.

# Day 2 – Data Cleaning and Data Visualization

## Project: Crop Recommendation System 🌱

### 1. Objective
The main objective of Day 2 was to clean the Crop Recommendation dataset and perform Exploratory Data Analysis (EDA) using Python visualization libraries.

### 2. Dataset Information

- **Dataset Name:** Crop Recommendation Dataset
- **Source:** Crop Recommendation Dataset
- **Total Rows:** 2200
- **Total Columns:** 8
- **Target Column:** `label`
- **Target Values:** 22 different crop categories
- **Problem Type:** Multi-class Classification

### 3. Libraries Used

- Pandas – Data manipulation and cleaning
- NumPy – Numerical operations
- Matplotlib – Data visualization
- Seaborn – Statistical visualization

### 4. Data Cleaning Steps

The following data cleaning operations were performed:

1. Loaded the dataset using Pandas.
2. Checked the first five and last five rows.
3. Checked dataset shape and information.
4. Checked missing values using `isnull().sum()`.
5. Checked duplicate records using `duplicated().sum()`.
6. Removed duplicate records if present.
7. Checked data types using `dtypes`.
8. Generated statistical summaries using `describe()`.
9. Checked unique values in the target column.
10. Checked possible outliers using boxplots.

### 5. Data Visualization

Performed the following visualizations to understand the dataset.

#### A. Overall Feature Distribution – Boxplot

**Observation:**
- Rainfall shows the highest variation among the features.
- Nitrogen (N), Phosphorus (P), and Potassium (K) contain some outliers.
- Temperature and pH show comparatively smaller ranges.
- Humidity values are mostly distributed between 60 and 90.

**Conclusion:** Soil nutrients and environmental conditions have different distributions, which are useful for crop prediction.

#### B. Nitrogen Distribution by Crop – Boxplot

**Observation:**
- Cotton has the highest median nitrogen value (approximately 120).
- Banana and muskmelon also show high nitrogen values.
- Chickpea has a median nitrogen value of approximately 40.
- Several crops, including apple, orange, lentil, and blackgram, have lower median nitrogen values.

**Conclusion:** Different crops have different nitrogen requirements, which helps the model recommend suitable crops based on soil conditions.

### 6. Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn

### 7. Key Learnings

- Learned how to clean a dataset using Pandas.
- Learned how to identify missing and duplicate values.
- Understood numerical and categorical columns.
- Learned how to identify outliers using boxplots.
- Understood how nitrogen levels vary across different crops.
- Learned how data visualization helps in understanding datasets before Machine Learning.

### 8. Next Steps

- Perform further Exploratory Data Analysis (EDA).
- Encode categorical target values.
- Split the dataset into training and testing sets.
- Train Machine Learning models.
- Evaluate model performance.

### Day 2 Status

**Completed:** Data Cleaning and Initial Data Visualization.

**Project Progress:** Explore → Clean → Visualize → Encode → Split → Train → Evaluate.
****
