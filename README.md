# Iris Flower Classification Dashboard 🌸

An end-to-end Machine Learning web application built using **Python, Streamlit, Scikit-learn, and Plotly** to explore, train, evaluate, and predict Iris flower species (*Setosa, Versicolor, Virginica*) based on physical measurements (Sepal Length, Sepal Width, Petal Length, Petal Width).

---

## 🌟 Project Overview
This application serves as an interactive machine learning dashboard designed to meet professional AI/ML internship requirements. It covers the entire data science pipeline:
1. **Data Exploration & Auditing**: Check shapes, datatypes, missing values, duplicates, and statistical descriptions.
2. **Exploratory Data Analysis (EDA)**: Render interactive scatter matrices (pairplots), histograms, box/violin plots, and correlation heatmaps.
3. **Hyperparameter Tuning & Training**: Fine-tune four classifiers (Logistic Regression, KNN, Decision Tree, Random Forest) in real-time.
4. **Performance Evaluation**: Review performance metrics (Accuracy, Precision, Recall, F1 score) alongside dynamic confusion matrices and classification reports.
5. **Real-time Inference**: Input raw measurements using sliders to predict the target species with probability breakdowns, log predictions, and download results as CSV.

---

## 🚀 Features
- **Responsive Navigation**: Structured sidebar navigation with seven functional dashboard tabs.
- **Rich Visual Aesthetics**: Modern UI styling with glassmorphism, animated elements, and responsive layout scaling.
- **Interactive Visualizations**: Dynamic charts powered by Plotly that support zooming, panning, and hovering.
- **Real-time Training**: Hyperparameter tuning controls with progress bars during compilation.
- **Cumulative Inference Logging**: Stores query history in Streamlit session memory to export as CSV.
- **Jupyter Notebook**: Fully-documented Jupyter Notebook mirroring the code structure for analysis.

---

## ⚙️ Installation & Running

### Prerequisites
- Python 3.9 or higher

### Steps to Run Locally

1. **Clone/Download the Workspace**:
   Open a terminal and navigate to the project directory:
   ```bash
   cd "Iris Flower Classification"
   ```

2. **Install Required Libraries**:
   Use `pip` to install dependencies listed in `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit Web Application**:
   Launch the web server using:
   ```bash
   streamlit run app.py
   ```
   The dashboard will automatically open in your default browser at `http://localhost:8501`.

4. **Run the Jupyter Notebook**:
   ```bash
   jupyter notebook notebooks/Iris_Classification.ipynb
   ```

---

## 📦 Required Libraries
The project dependencies include:
- `streamlit` (Web dashboard framework)
- `pandas` (Data manipulation)
- `numpy` (Numerical computation)
- `scikit-learn` (Machine learning library)
- `plotly` (Interactive plotting)
- `matplotlib` & `seaborn` (Static plotting libraries for notebook visualizations)
- `nbformat` & `ipykernel` (Jupyter notebook compiling utilities)

---

## 📊 Dataset Description
The Iris dataset is built into Scikit-learn (`sklearn.datasets.load_iris`). It contains **150 observations** (50 samples per species) representing three classes:
- **Iris Setosa**
- **Iris Versicolor**
- **Iris Virginica**

Features tracked:
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

---

## 🏆 Model Performance Summary
*Note: Evaluated on a 20% validation split (30 samples).*

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 Score (Macro) |
|---|---|---|---|---|
| **Logistic Regression** | 1.000 | 1.000 | 1.000 | 1.000 |
| **K-Nearest Neighbors** | 1.000 | 1.000 | 1.000 | 1.000 |
| **Decision Tree** | 1.000 | 1.000 | 1.000 | 1.000 |
| **Random Forest** | 1.000 | 1.000 | 1.000 | 1.000 |

*Performance may vary marginally based on custom hyperparameter selections chosen in the "Model Training" tab.*

---

## 🖼️ Screenshots Placeholder
*(Add actual screenshots of the application tabs here)*
- **Dashboard Overview**: Welcomes users with key dataset metrics.
- **Dataset Explorer**: Renders raw data previews and null/duplicate checks.
- **EDA & Visualizations**: Interactive Plotly plots and correlations.
- **Prediction Card**: Visualizes target probability gauges.

---

## 🔮 Future Improvements
1. **Cross-Validation**: Incorporate $k$-fold cross-validation values to report generalized out-of-fold metrics.
2. **Additional Algorithms**: Integrate Support Vector Classifiers (SVC) and simple Multi-Layer Perceptrons.
3. **Advanced Model Explainability**: Use SHAP values to explain prediction decisions interactively.
