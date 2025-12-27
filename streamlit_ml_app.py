import pandas as pd
from sklearn.preprocessing import LabelEncoder
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import time
import matplotlib.pyplot as plt
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="ML Model Performance Evaluator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    /* Make metric values more visible - Force dark text on white background */
    [data-testid="stMetric"] {
        background-color: #ffffff !important;
        border: 1px solid #e0e0e0 !important;
        padding: 1rem !important;
        border-radius: 0.5rem !important;
        border-left: 4px solid #667eea !important;
    }
    [data-testid="stMetricValue"] {
        color: #000000 !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricValue"] > div {
        color: #000000 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #262730 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricLabel"] > div {
        color: #262730 !important;
    }
    [data-testid="stMetricDelta"] {
        font-weight: 600 !important;
    }
    .dataset-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Header Section
st.markdown('<h1 class="main-header">🤖 Machine Learning Model Evaluator</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">CNS3102 Python Programming | Performance Evaluation on Multiple Datasets</p>', unsafe_allow_html=True)

st.markdown("---")

# Sidebar with enhanced styling
st.sidebar.markdown("### ⚙️ Configuration Panel")
st.sidebar.markdown("---")

dataset_name = st.sidebar.selectbox(
    "📊 Select Dataset",
    ("Medical Dataset", "Banana Quality"),
    help="Choose the dataset to evaluate"
)

classifier_name = st.sidebar.selectbox(
    "🔬 Select Classifier",
    ("Random Forest", "SVM", "Logistic Regression"),
    help="Choose the machine learning classifier"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📈 About")
st.sidebar.info("""
This application evaluates and compares the performance of different ML models across multiple datasets.
Metrics include accuracy, training time, and testing time.
""")

label_encoder = LabelEncoder()

def get_dataset(dataset_name):
    if dataset_name == "Medical Dataset":
        df = pd.read_csv('Medicaldataset.csv')
        df.drop(columns=['Gender'], inplace=True)
        X = df.drop('Result', axis=1)
        y = df['Result']
        df['Result'] = label_encoder.fit_transform(df['Result'])
    else:
        df = pd.read_csv('banana_quality.csv')
        X = df.drop('Quality', axis=1)
        y = df['Quality']
        df['Quality'] = label_encoder.fit_transform(df['Quality'])
    
    return X, y, df

# Get dataset
X, y, df = get_dataset(dataset_name)

# Dataset Information Section
st.markdown(f"### 📁 {dataset_name}")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Samples", len(df))
with col2:
    st.metric("Features", len(X.columns))
with col3:
    st.metric("Classes", len(y.unique()) if hasattr(y, 'unique') else len(set(y)))

# Dataset Preview
with st.expander("📋 View Dataset Preview", expanded=False):
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Showing first 10 rows of {len(df)} total rows")

st.markdown("---")

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define the classifiers
classifiers = {
    'Random Forest': RandomForestClassifier(),
    'SVM': SVC(),
    'Logistic Regression': LogisticRegression(max_iter=1000)
}

# Function to train and evaluate classifiers
def evaluate_classifier(clf, X_train, y_train, X_test, y_test):
    start_train = time.time()
    clf.fit(X_train, y_train)
    end_train = time.time()

    start_test = time.time()
    y_pred = clf.predict(X_test)
    end_test = time.time()

    accuracy = accuracy_score(y_test, y_pred) * 100
    train_time = (end_train - start_train) * 1000
    test_time = (end_test - start_test) * 1000

    return accuracy, train_time, test_time

# Evaluate classifiers with progress indicator
st.markdown("### 🔄 Training Models...")
progress_bar = st.progress(0)
status_text = st.empty()

results = {
    'Classifier': [],
    'Accuracy (%)': [],
    'Train Time (ms)': [],
    'Test Time (ms)': []
}

for idx, (name, clf) in enumerate(classifiers.items()):
    status_text.text(f'Training {name}...')
    accuracy, train_time, test_time = evaluate_classifier(clf, X_train, y_train, X_test, y_test)
    results['Classifier'].append(name)
    results['Accuracy (%)'].append(accuracy)
    results['Train Time (ms)'].append(train_time)
    results['Test Time (ms)'].append(test_time)
    progress_bar.progress((idx + 1) / len(classifiers))

progress_bar.empty()
status_text.empty()

# Create a DataFrame to display the results
results_df = pd.DataFrame(results)

# Display Results Table
st.markdown("### 📊 Model Performance Summary")
st.dataframe(
    results_df.style.format({
        'Accuracy (%)': '{:.2f}%',
        'Train Time (ms)': '{:.2f} ms',
        'Test Time (ms)': '{:.2f} ms'
    }).background_gradient(subset=['Accuracy (%)'], cmap='RdYlGn'),
    use_container_width=True
)

st.markdown("---")

# Visualization Section
st.markdown("### 📈 Performance Visualizations")

# Plot Model vs Accuracy
def plot_model_vs_accuracy(dataset_name):
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#667eea', '#764ba2', '#f093fb']
    bars = ax.bar(results_df['Classifier'], results_df['Accuracy (%)'], color=colors, edgecolor='white', linewidth=2)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')

    ax.set_title(f'Model vs Accuracy ({dataset_name})', fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Classifier Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax.set_ylim([0, max(results_df['Accuracy (%)']) * 1.1])
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

plot_model_vs_accuracy(dataset_name)

# Plot Train Time vs Model
def plot_train_time_vs_model(dataset_name):
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#ff6b6b', '#ee5a6f', '#ff7979']
    bars = ax.bar(results_df['Classifier'], results_df['Train Time (ms)'], color=colors, edgecolor='white', linewidth=2)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f} ms',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')

    ax.set_title(f'Train Time vs Model ({dataset_name})', fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Classifier Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('Train Time (ms)', fontsize=14, fontweight='bold')
    ax.set_ylim([0, max(results_df['Train Time (ms)']) * 1.1])
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

plot_train_time_vs_model(dataset_name)

# Plot Test Time vs Model
def plot_test_time_vs_model(dataset_name):
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#4ecdc4', '#44a08d', '#5cb8b1']
    bars = ax.bar(results_df['Classifier'], results_df['Test Time (ms)'], color=colors, edgecolor='white', linewidth=2)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f} ms',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')

    ax.set_title(f'Test Time vs Model ({dataset_name})', fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Classifier Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('Test Time (ms)', fontsize=14, fontweight='bold')
    ax.set_ylim([0, max(results_df['Test Time (ms)']) * 1.1])
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

plot_test_time_vs_model(dataset_name)

st.markdown("---")

# Selected Classifier Detailed Results
st.markdown("### 🎯 Detailed Results")

def get_classifier(classifier_name):
    selected_classifier = results_df[results_df['Classifier'] == classifier_name]
    if not selected_classifier.empty:
        accuracy = selected_classifier['Accuracy (%)'].values[0]
        train_time = selected_classifier['Train Time (ms)'].values[0]
        test_time = selected_classifier['Test Time (ms)'].values[0]
        
        # Find best metrics
        best_accuracy = results_df['Accuracy (%)'].max()
        best_train_time = results_df['Train Time (ms)'].min()
        best_test_time = results_df['Test Time (ms)'].min()
        
        # Display metrics in columns
        col1, col2, col3 = st.columns(3)
        
        with col1:
            delta_acc = accuracy - best_accuracy if accuracy != best_accuracy else 0
            st.metric(
                "Accuracy",
                f"{accuracy:.2f}%",
                delta=f"{delta_acc:.2f}%" if delta_acc > 0 else None,
                delta_color="normal" if accuracy == best_accuracy else "off"
            )
        
        with col2:
            delta_train = train_time - best_train_time if train_time != best_train_time else 0
            st.metric(
                "Training Time",
                f"{train_time:.2f} ms",
                delta=f"{delta_train:.2f} ms" if delta_train > 0 else None,
                delta_color="inverse" if train_time == best_train_time else "normal"
            )
        
        with col3:
            delta_test = test_time - best_test_time if test_time != best_test_time else 0
            st.metric(
                "Testing Time",
                f"{test_time:.2f} ms",
                delta=f"{delta_test:.2f} ms" if delta_test > 0 else None,
                delta_color="inverse" if test_time == best_test_time else "normal"
            )
        
        # Additional info box
        if accuracy == best_accuracy:
            st.success(f"🏆 {classifier_name} has the highest accuracy!")
        if train_time == best_train_time:
            st.info(f"⚡ {classifier_name} has the fastest training time!")
        if test_time == best_test_time:
            st.info(f"🚀 {classifier_name} has the fastest testing time!")
    else:
        st.warning("Please select a classifier.")

get_classifier(classifier_name)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem 0;'>
    <p>Developed for CNS3102 Python Programming</p>
    <p>Muhamad Hazami bin Jamil (Leader) | Lok Yong Xue | Tan Kah Jun</p>
</div>
""", unsafe_allow_html=True)
