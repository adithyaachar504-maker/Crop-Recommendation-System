# 🌱 Crop Recommendation System Using Machine Learning

## 1. Project Overview

The Crop Recommendation System is a Machine Learning-based project that recommends the most suitable crop based on soil nutrients and weather conditions.

The system analyzes Nitrogen (N), Phosphorus (P), Potassium (K), temperature, humidity, soil pH and rainfall to predict the best crop for cultivation.

## 2. Problem Statement

Farmers often face difficulties in selecting suitable crops based on soil and environmental conditions.

This project uses Machine Learning classification algorithms to recommend suitable crops based on the given agricultural data.

## 3. Dataset

**Dataset Name:** Crop Recommendation Dataset

**Source:** Kaggle

**Dataset Link:** https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

### Input Features

| Feature | Description |
|---|---|
| N | Nitrogen |
| P | Phosphorus |
| K | Potassium |
| Temperature | Temperature in Celsius |
| Humidity | Humidity percentage |
| ph | Soil pH value |
| Rainfall | Rainfall in mm |

**Target Variable:** `label` (Crop Name)

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit

## 5. Machine Learning Algorithms

The following classification algorithms are used:

1. Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (Linear SVM)
4. Random Forest Classifier

The models are compared using Accuracy, Precision, Recall and F1-score to identify the best-performing model.

## 6. Project Workflow

1. Dataset loading
2. Exploratory Data Analysis (EDA)
3. Missing value and duplicate checking
4. Data visualization
5. Feature selection
6. Train-test splitting
7. Feature scaling
8. Model training
9. Model comparison
10. Classification report
11. Confusion matrix
12. Crop prediction
13. Model saving

## 7. Installation

Install the required Python libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib streamlit
```

## 8. How to Run the Project

1. Download or clone the project repository.
2. Place `Crop_recommendation.csv` in the project folder.
3. Open the Jupyter Notebook.
4. Run all cells from top to bottom.
5. Train and compare the classification models.
6. Generate the crop prediction.

To run the Streamlit application (after creating `app.py`):

```bash
streamlit run app.py
```

## 9. Expected Output

The system predicts a suitable crop based on the provided soil and weather conditions.

**Example Input:**

- Nitrogen: 90
- Phosphorus: 42
- Potassium: 43
- Temperature: 20.9
- Humidity: 82
- pH: 6.5
- Rainfall: 202.9

**Output:** Predicted crop name.

## 10. Evaluation Metrics

The classification models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 11. Future Enhancements

- Develop a user-friendly Streamlit application.
- Add Kannada, Hindi and Malayalam language support.
- Include more agricultural datasets.
- Provide crop recommendations based on regional conditions.
- Add fertilizer recommendation functionality.

## 12. Conclusion

The Crop Recommendation System uses Machine Learning classification algorithms to identify suitable crops based on soil nutrients and weather conditions.

This project helps demonstrate how Machine Learning can be applied to agriculture to support data-driven crop selection.

---

**Project Title:** Crop Recommendation System Using Machine Learning

**Domain:** Machine Learning / Agriculture

**Project Type:** Multi-Class Classification
