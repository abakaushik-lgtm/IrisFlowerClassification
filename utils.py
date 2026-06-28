import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go

def load_iris_data():
    """Loads the Scikit-learn Iris dataset and returns a Pandas DataFrame and the raw iris object."""
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    return df, iris

def get_train_test_data(df):
    """Splits the dataset into training and test sets using fixed random state for reproducibility."""
    X = df.iloc[:, :4]
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

def train_model(model_name, X_train, y_train, **hyperparameters):
    """Trains one of the supported models with custom hyperparameters."""
    if model_name == "Logistic Regression":
        C = hyperparameters.get('C', 1.0)
        max_iter = hyperparameters.get('max_iter', 200)
        model = LogisticRegression(C=C, max_iter=max_iter, random_state=42)
    elif model_name == "K-Nearest Neighbors":
        n_neighbors = hyperparameters.get('n_neighbors', 5)
        weights = hyperparameters.get('weights', 'uniform')
        model = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
    elif model_name == "Decision Tree":
        max_depth = hyperparameters.get('max_depth', None)
        criterion = hyperparameters.get('criterion', 'gini')
        model = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=42)
    elif model_name == "Random Forest":
        n_estimators = hyperparameters.get('n_estimators', 100)
        max_depth = hyperparameters.get('max_depth', None)
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, target_names):
    """Evaluates a trained model and returns key classification metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')
    
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    report_text = classification_report(y_test, y_pred, target_names=target_names)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'classification_report_dict': report,
        'classification_report_text': report_text,
        'predictions': y_pred,
        'probabilities': y_proba
    }

# Plotly functions
def plot_pairplot(df):
    """Generates an interactive scatter matrix (pairplot) colored by species."""
    fig = px.scatter_matrix(
        df,
        dimensions=['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)'],
        color='species',
        color_discrete_map={'setosa': '#636EFA', 'versicolor': '#EF553B', 'virginica': '#00CC96'},
        title="Interactive Pairplot of Iris Features",
        labels={col: col.replace(' (cm)', '') for col in df.columns}
    )
    fig.update_layout(
        height=700,
        dragmode='select',
        hovermode='closest',
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_correlation_heatmap(df):
    """Generates an interactive correlation heatmap for numeric features."""
    features = df.iloc[:, :4]
    corr = features.corr()
    fig = px.imshow(
        corr,
        text_auto=".3f",
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1,
        labels=dict(x="Feature", y="Feature", color="Correlation"),
        title="Correlation Heatmap of Features"
    )
    fig.update_layout(height=450, margin=dict(l=40, r=40, t=50, b=40))
    return fig

def plot_box_plots(df):
    """Generates box plots for all physical features grouped by species."""
    melted = df.melt(id_vars=['species'], value_vars=['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)'],
                     var_name='Feature', value_name='Value')
    fig = px.box(
        melted,
        x='Feature',
        y='Value',
        color='species',
        color_discrete_map={'setosa': '#636EFA', 'versicolor': '#EF553B', 'virginica': '#00CC96'},
        title="Feature Distribution by Species (Box Plots)",
        points="all"
    )
    fig.update_layout(height=500, boxmode='group', margin=dict(l=40, r=40, t=50, b=40))
    return fig

def plot_violin_plots(df):
    """Generates violin plots for all physical features grouped by species."""
    melted = df.melt(id_vars=['species'], value_vars=['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)'],
                     var_name='Feature', value_name='Value')
    fig = px.violin(
        melted,
        x='Feature',
        y='Value',
        color='species',
        color_discrete_map={'setosa': '#636EFA', 'versicolor': '#EF553B', 'virginica': '#00CC96'},
        box=True,
        points="all",
        title="Feature Density & Ranges by Species (Violin Plots)"
    )
    fig.update_layout(height=500, violinmode='group', margin=dict(l=40, r=40, t=50, b=40))
    return fig

def plot_histograms(df, feature):
    """Generates an interactive histogram with marginal box plots for a specific feature."""
    fig = px.histogram(
        df,
        x=feature,
        color='species',
        color_discrete_map={'setosa': '#636EFA', 'versicolor': '#EF553B', 'virginica': '#00CC96'},
        barmode='overlay',
        marginal='box',
        nbins=25,
        title=f"Histogram and Box Plot for {feature}"
    )
    fig.update_layout(height=450, opacity=0.75, margin=dict(l=40, r=40, t=50, b=40))
    return fig

def plot_confusion_matrix_heatmap(cm, target_names):
    """Plots a confusion matrix heatmap using Plotly."""
    fig = px.imshow(
        cm,
        x=target_names,
        y=target_names,
        text_auto=True,
        color_continuous_scale='Blues',
        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
        title="Confusion Matrix Heatmap"
    )
    fig.update_layout(
        xaxis_title="Predicted Species",
        yaxis_title="Actual Species",
        height=400,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_feature_importance_chart(model, feature_names):
    """Creates a bar chart visualizing feature importance for models that support it."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        # Proxy for feature importance using average absolute weight coefficients
        importances = np.mean(np.abs(model.coef_), axis=0)
        if importances.sum() > 0:
            importances = importances / importances.sum()
    else:
        return None
        
    df_imp = pd.DataFrame({
        'Feature': [f.replace(' (cm)', '') for f in feature_names],
        'Importance': importances
    }).sort_values(by='Importance', ascending=True)
    
    fig = px.bar(
        df_imp,
        x='Importance',
        y='Feature',
        orientation='h',
        title="Model Feature Importance",
        color='Importance',
        color_continuous_scale='Viridis'
    )
    fig.update_layout(height=350, margin=dict(l=40, r=40, t=50, b=40))
    return fig

def plot_model_comparison_bar(results_df):
    """Creates a grouped bar chart comparing performance metrics across different models."""
    melted = results_df.melt(id_vars=['Model'], value_vars=['Accuracy', 'Precision', 'Recall', 'F1 Score'],
                             var_name='Metric', value_name='Score')
    fig = px.bar(
        melted,
        x='Model',
        y='Score',
        color='Metric',
        barmode='group',
        title="Model Performance Comparison Summary",
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig.update_layout(yaxis_range=[0, 1.05], height=500, margin=dict(l=40, r=40, t=50, b=40))
    return fig
