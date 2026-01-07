from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, classification_report
from sklearn.tree import DecisionTreeClassifier, plot_tree
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


# Set page config
st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("💳 Credit Card Default Prediction System")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("Navigation")
    page = st.radio("Select Page:", [
        "📊 Data Overview",
        "📈 Exploratory Analysis",
        "🤖 Model Training",
        "🔮 Prediction",
        "📉 Model Evaluation",
        "🌳 Decision Tree"
    ])

# Load data


@st.cache_data
def load_data():
    df = pd.read_csv('dataset/default of credit card clients.csv', header=1)
    return df


df = load_data()

# Page: Data Overview
if page == "📊 Data Overview":
    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", df.shape[0])
    with col2:
        st.metric("Total Features", df.shape[1])
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())
    with col4:
        default_rate = (df['default payment next month'].sum() / len(df)) * 100
        st.metric("Default Rate", f"{default_rate:.2f}%")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Statistics")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Data Types")
    st.write(df.dtypes)

    st.subheader("Missing Values")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        st.dataframe(missing[missing > 0])
    else:
        st.success("✅ No missing values found!")

# Page: Exploratory Analysis
elif page == "📈 Exploratory Analysis":
    st.header("Exploratory Data Analysis")

    tab1, tab2, tab3 = st.tabs(
        ["Distributions", "Correlations", "Default Analysis"])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Age Distribution")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.histplot(df['AGE'], bins=30, color='green', kde=True, ax=ax)
            plt.title('Distribution of Age')
            plt.xlabel('Age')
            st.pyplot(fig)

        with col2:
            st.subheader("Credit Limit Distribution")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.histplot(df['LIMIT_BAL'], bins=30,
                         color='orange', kde=True, ax=ax)
            plt.title('Distribution of Credit Limit')
            plt.xlabel('Credit Limit')
            st.pyplot(fig)

    with tab2:
        st.subheader("Correlation Heatmap")
        corr = df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))

        fig, ax = plt.subplots(figsize=(12, 10))
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        sns.heatmap(corr, mask=mask, cmap=cmap, vmax=.3, center=0,
                    square=True, linewidths=.5, cbar_kws={'shrink': .5}, ax=ax)
        plt.title('Correlation Matrix')
        st.pyplot(fig)

    with tab3:
        st.subheader("Default vs No Default Analysis")

        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(8, 5))
            df['default payment next month'].value_counts().plot(
                kind='bar', ax=ax, color=['green', 'red'])
            ax.set_xlabel('Default Status')
            ax.set_ylabel('Count')
            ax.set_title('Default Payment Distribution')
            ax.set_xticklabels(['No Default', 'Default'], rotation=0)
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(8, 5))
            default_pct = df['default payment next month'].value_counts(
                normalize=True) * 100
            colors = ['green', 'red']
            ax.pie(default_pct, labels=['No Default', 'Default'], autopct='%1.1f%%',
                   colors=colors, startangle=90)
            ax.set_title('Default Payment Percentage')
            st.pyplot(fig)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Age by Default Status")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df, x='default payment next month',
                        y='AGE', ax=ax)
            ax.set_xticklabels(['No Default', 'Default'])
            ax.set_xlabel('Default Status')
            st.pyplot(fig)

        with col2:
            st.subheader("Credit Limit by Default Status")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df, x='default payment next month',
                        y='LIMIT_BAL', ax=ax)
            ax.set_xticklabels(['No Default', 'Default'])
            ax.set_xlabel('Default Status')
            st.pyplot(fig)

# Page: Model Training
elif page == "🤖 Model Training":
    st.header("Model Training & Comparison")

    # Data preparation
    df_clean = df.dropna()
    X = df_clean.drop('default payment next month', axis=1)
    y = df_clean['default payment next month']

    # Feature scaling
    categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
    numerical_cols = [col for col in X.columns if col not in categorical_cols]

    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=0, stratify=y
    )

    # SMOTE for handling imbalanced data
    sm = SMOTE(random_state=2)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    st.info("📊 Training data prepared with SMOTE for handling class imbalance")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Original Training Samples", len(X_train))
    with col2:
        st.metric("After SMOTE", len(X_train_res))

    # Train models
    st.subheader("Training Models...")

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=0),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=0, min_samples_split=20, min_samples_leaf=10),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=0),
        'XGBoost': XGBClassifier(learning_rate=0.1, objective='binary:logistic',
                                 random_state=0, eval_metric='logloss')
    }

    results_list = []

    progress_bar = st.progress(0)
    for idx, (model_name, model) in enumerate(models.items()):
        with st.spinner(f"Training {model_name}..."):
            model.fit(X_train_res, y_train_res)
            y_pred = model.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)
            roc = roc_auc_score(y_test, y_pred)

            results_list.append({
                'Model': model_name,
                'Accuracy': accuracy * 100,
                'ROC AUC': roc
            })

        progress_bar.progress((idx + 1) / len(models))

    st.success("✅ Model training completed!")

    # Display results
    st.subheader("Model Comparison Results")
    df_results = pd.DataFrame(results_list)
    st.dataframe(df_results, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=df_results, x='Accuracy',
                    y='Model', color='steelblue', ax=ax)
        ax.set_xlabel('Accuracy (%)')
        ax.set_title('Model Comparison - Accuracy')
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=df_results, x='ROC AUC',
                    y='Model', color='coral', ax=ax)
        ax.set_xlabel('ROC AUC Score')
        ax.set_title('Model Comparison - ROC AUC')
        st.pyplot(fig)

# Page: Prediction
elif page == "🔮 Prediction":
    st.header("Make a Prediction")

    # Load and prepare data
    df_clean = df.dropna()
    X = df_clean.drop('default payment next month', axis=1)
    y = df_clean['default payment next month']

    categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
    numerical_cols = [col for col in X.columns if col not in categorical_cols]

    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=0, stratify=y
    )

    sm = SMOTE(random_state=2)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    # Train the best model (XGBoost)
    classifier = XGBClassifier(learning_rate=0.1, n_estimators=100,
                               eval_metric='logloss', random_state=0)
    classifier.fit(X_train_res, y_train_res)

    st.write("Enter customer information to predict credit card default probability:")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        limit_bal = st.number_input(
            "Credit Limit", min_value=10000, max_value=1000000, value=200000, step=10000)
        sex = st.selectbox(
            "Sex", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")

    with col2:
        education = st.selectbox("Education", [1, 2, 3, 4],
                                 format_func=lambda x: ["", "Graduate School", "University", "High School", "Others"][x])
        marriage = st.selectbox("Marriage Status", [1, 2, 3],
                                format_func=lambda x: ["", "Married", "Single", "Divorced"][x])
        pay_status = st.selectbox("Repayment Status (Most Recent)", [-1, 0, 1, 2],
                                  format_func=lambda x: ["Pay Duly", "Pay Duly", "1 Month Revolving", "2 Months Revolving", "3 Months Revolving"][x+1] if x >= -1 else "")

    with col3:
        bill_amt = st.number_input(
            "Bill Amount", min_value=0, max_value=1000000, value=50000, step=10000)
        prev_pay_amt = st.number_input(
            "Previous Payment Amount", min_value=0, max_value=1000000, value=25000, step=5000)

    if st.button("🔮 Predict Default Risk", key="predict_button", use_container_width=True):
        # Create input dataframe with all features
        input_data = pd.DataFrame()

        # Add the provided features
        input_data['AGE'] = [age]
        input_data['LIMIT_BAL'] = [limit_bal]
        input_data['SEX'] = [sex]
        input_data['EDUCATION'] = [education]
        input_data['MARRIAGE'] = [marriage]
        input_data['PAY_1'] = [pay_status]
        input_data['BILL_AMT1'] = [bill_amt]
        input_data['PAY_AMT1'] = [prev_pay_amt]

        # Fill missing features with 0
        for col in X.columns:
            if col not in input_data.columns:
                input_data[col] = 0

        # Reorder columns to match training data
        input_data = input_data[X.columns]

        # Scale numerical features
        input_scaled = input_data.copy()
        input_scaled[numerical_cols] = scaler.transform(
            input_data[numerical_cols])

        # Make prediction
        prediction = classifier.predict(input_scaled)[0]
        probability = classifier.predict_proba(input_scaled)[0]

        # Display results
        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 0:
                st.success("✅ **Low Risk of Default**")
            else:
                st.error("⚠️ **High Risk of Default**")

            st.metric("Default Probability", f"{probability[1]*100:.2f}%")
            st.metric("No Default Probability", f"{probability[0]*100:.2f}%")

        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            colors = ['green', 'red']
            labels = ['No Default', 'Default']
            ax.bar(labels, probability, color=colors, alpha=0.7)
            ax.set_ylabel('Probability')
            ax.set_title('Default Risk Prediction')
            ax.set_ylim([0, 1])
            for i, v in enumerate(probability):
                ax.text(i, v + 0.02, f'{v*100:.2f}%',
                        ha='center', fontweight='bold')
            st.pyplot(fig)

# Page: Model Evaluation
elif page == "📉 Model Evaluation":
    st.header("Model Evaluation Metrics")

    # Load and prepare data
    df_clean = df.dropna()
    X = df_clean.drop('default payment next month', axis=1)
    y = df_clean['default payment next month']

    categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
    numerical_cols = [col for col in X.columns if col not in categorical_cols]

    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=0, stratify=y
    )

    sm = SMOTE(random_state=2)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    # Train XGBoost model
    classifier = XGBClassifier(learning_rate=0.1, n_estimators=100,
                               eval_metric='logloss', random_state=0)
    classifier.fit(X_train_res, y_train_res)

    y_pred = classifier.predict(X_test)
    y_prob = classifier.predict_proba(X_test)[:, 1]

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, cmap='Blues', annot=True, fmt='d', linewidths=2, cbar=True,
                annot_kws={'fontsize': 14}, ax=ax,
                yticklabels=['No Default', 'Default'],
                xticklabels=['Predicted No Default', 'Predicted Default'])
    plt.title('Confusion Matrix', fontsize=16)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    st.pyplot(fig)

    # Classification Report
    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, target_names=[
                                   'No Default', 'Default'], output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df, use_container_width=True)

    # ROC Curve
    st.subheader("ROC Curve")
    from sklearn.metrics import roc_curve, auc

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='#b01717', linewidth=2,
            label=f'AUC = {roc_auc:.3f}')
    ax.plot([0, 1], [0, 1], linestyle='--', color='#174ab0', linewidth=2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve', fontsize=14)
    ax.legend(loc='lower right', fontsize=12)
    st.pyplot(fig)

    # Feature Importance
    st.subheader("Top 15 Important Features")
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': classifier.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=feature_importance.head(15), x='Importance', y='Feature',
                palette='viridis', ax=ax)
    plt.title('Top 15 Important Features')
    plt.xlabel('Importance Score')
    st.pyplot(fig)

    st.subheader("Feature Importance Table")
    st.dataframe(feature_importance.head(20), use_container_width=True)

# Page: Decision Tree Visualization
elif page == "🌳 Decision Tree":
    st.header("Decision Tree Visualization & Analysis")

    # Load and prepare data
    df_clean = df.dropna()
    X = df_clean.drop('default payment next month', axis=1)
    y = df_clean['default payment next month']

    categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
    numerical_cols = [col for col in X.columns if col not in categorical_cols]

    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=0, stratify=y
    )

    sm = SMOTE(random_state=2)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    # Train Decision Tree
    dt_classifier = DecisionTreeClassifier(max_depth=5, random_state=0,
                                           min_samples_split=20, min_samples_leaf=10)
    dt_classifier.fit(X_train_res, y_train_res)

    y_pred_dt = dt_classifier.predict(X_test)
    y_prob_dt = dt_classifier.predict_proba(X_test)[:, 1]

    # Decision Tree Metrics
    st.subheader("Decision Tree Performance Metrics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        accuracy_dt = accuracy_score(y_test, y_pred_dt)
        st.metric("Accuracy", f"{accuracy_dt*100:.2f}%")

    with col2:
        from sklearn.metrics import roc_auc_score, precision_score, recall_score
        roc_dt = roc_auc_score(y_test, y_pred_dt)
        st.metric("ROC AUC", f"{roc_dt:.4f}")

    with col3:
        precision_dt = precision_score(y_test, y_pred_dt)
        st.metric("Precision", f"{precision_dt:.4f}")

    with col4:
        recall_dt = recall_score(y_test, y_pred_dt)
        st.metric("Recall", f"{recall_dt:.4f}")

    # Confusion Matrix
    st.subheader("Decision Tree Confusion Matrix")
    cm_dt = confusion_matrix(y_test, y_pred_dt)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm_dt, cmap='Greens', annot=True, fmt='d', linewidths=2, cbar=True,
                annot_kws={'fontsize': 14}, ax=ax,
                yticklabels=['No Default', 'Default'],
                xticklabels=['Predicted No Default', 'Predicted Default'])
    plt.title('Decision Tree - Confusion Matrix', fontsize=16)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    st.pyplot(fig)

    # Decision Tree Visualization
    st.subheader("Decision Tree Structure")
    st.info("📊 Pohon keputusan menunjukkan bagaimana model membuat keputusan untuk memprediksi default. Setiap node menampilkan kondisi split, jumlah sampel, dan distribusi kelas.")

    fig, ax = plt.subplots(figsize=(25, 15))
    plot_tree(dt_classifier, feature_names=X.columns, class_names=['No Default', 'Default'],
              filled=True, rounded=True, fontsize=9, ax=ax)
    plt.title('Decision Tree Visualization', fontsize=18, fontweight='bold')
    st.pyplot(fig)

    # ROC Curve
    st.subheader("Decision Tree ROC Curve")
    from sklearn.metrics import roc_curve, auc

    fpr_dt, tpr_dt, _ = roc_curve(y_test, y_prob_dt)
    roc_auc_dt = auc(fpr_dt, tpr_dt)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_dt, tpr_dt, color='#2ecc71', linewidth=2,
            label=f'AUC = {roc_auc_dt:.3f}')
    ax.plot([0, 1], [0, 1], linestyle='--', color='#34495e', linewidth=2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Decision Tree - ROC Curve', fontsize=14)
    ax.legend(loc='lower right', fontsize=12)
    st.pyplot(fig)

    # Decision Tree Feature Importance
    st.subheader("Decision Tree Feature Importance")
    dt_feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': dt_classifier.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=dt_feature_importance.head(15), x='Importance', y='Feature',
                palette='Greens_r', ax=ax)
    plt.title('Decision Tree - Top 15 Important Features')
    plt.xlabel('Importance Score')
    st.pyplot(fig)

    st.subheader("Decision Tree Feature Importance Table")
    st.dataframe(dt_feature_importance.head(20), use_container_width=True)

    # Tree Statistics
    st.subheader("Decision Tree Statistics")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Tree Depth", dt_classifier.get_depth())

    with col2:
        st.metric("Number of Leaves", dt_classifier.get_n_leaves())

    with col3:
        st.metric("Number of Features Used", dt_classifier.n_features_in_)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><small>Credit Card Default Prediction System | Created with Streamlit</small></p>
</div>
""", unsafe_allow_html=True)
