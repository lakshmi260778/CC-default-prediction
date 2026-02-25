import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import shap

# Fix for sklearn version compatibility when loading older pickled models
import sklearn.compose._column_transformer as ct
if not hasattr(ct, '_RemainderColsList'):
    class _RemainderColsList(list):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
    ct._RemainderColsList = _RemainderColsList

# Fix for SimpleImputer _fill_dtype attribute - patch the module to add missing attribute
import sklearn.impute._base as impute_base
import types

# Add _fill_dtype property to SimpleImputer class if missing
if not hasattr(impute_base.SimpleImputer, '_fill_dtype'):
    @property
    def _fill_dtype(self):
        if not hasattr(self, '__fill_dtype'):
            # Infer dtype from statistics or default to float64
            if hasattr(self, 'statistics_') and self.statistics_ is not None:
                import numpy as np
                self.__fill_dtype = np.array(self.statistics_).dtype
            else:
                import numpy as np
                self.__fill_dtype = np.float64
        return self.__fill_dtype
    
    @_fill_dtype.setter
    def _fill_dtype(self, value):
        self.__fill_dtype = value
    
    impute_base.SimpleImputer._fill_dtype = _fill_dtype

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Credit Card Default Early Warning",
    layout="centered"
)

st.title("🏦 Credit Card Default Early Warning System")
st.markdown("Predict probability of credit card payment default.")

# -------------------------------
# Load Model & Pipeline
# -------------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open("CCPDPmodelV1.pkl", "rb"))
    return model

model = load_model()

# -------------------------------
# Risk Bucket Logic (Fixed)
# -------------------------------
def assign_risk(prob, pay_0=None):
    # Override: High delay in payment automatically triggers high risk
    if pay_0 is not None and pay_0 >= 6:
        return "High Risk 🔴"
    
    if prob < 0.30:
        return "Low Risk 🟢"
    elif prob < 0.60:
        return "Medium Risk 🟡"
    else:
        return "High Risk 🔴"

# -------------------------------
# Sidebar Navigation
# -------------------------------
section = st.sidebar.radio(
    "Choose Mode",
    ["Single Customer Prediction", "Bulk CSV Upload", "Prediction Visualization"]
)

# ==========================================================
# 1️⃣ SINGLE CUSTOMER PREDICTION
# ==========================================================
if section == "Single Customer Prediction":

    st.subheader("Enter Customer Details")
    
    # Row 1: Numeric features
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        limit_bal = st.number_input("Credit Limit", min_value=0, help="LIMIT_BAL")
    with col2:
        age = st.number_input("Age", min_value=18, max_value=100)
    with col3:
        bill_amt1 = st.number_input("Bill Amount", min_value=0, help="BILL_AMT1")
    with col4:
        pay_amt1 = st.number_input("Payment Amount", min_value=0, help="PAY_AMT1")

    # Row 2: Categorical features
    col5, col6, col7, col8 = st.columns(4)
    with col5:
        sex = st.selectbox("Sex", options=[1, 2], format_func=lambda x: "Male" if x == 1 else "Female", help="SEX")
    with col6:
        education = st.selectbox("Education", options=[1, 2, 3, 4], 
                                  format_func=lambda x: {1: "Graduate", 2: "University", 3: "High School", 4: "Others"}[x],
                                  help="EDUCATION")
    with col7:
        marriage = st.selectbox("Marriage", options=[1, 2, 3], 
                                 format_func=lambda x: {1: "Married", 2: "Single", 3: "Others"}[x],
                                 help="MARRIAGE")
    with col8:
        pay_0_options = {
            -2: "-2: No consumption",
            -1: "-1: Paid in full",
            0: "0: Revolving credit",
            1: "1: Delay 1 month",
            2: "2: Delay 2 months",
            3: "3: Delay 3 months",
            4: "4: Delay 4 months",
            5: "5: Delay 5 months",
            6: "6: Delay 6 months",
            7: "7: Delay 7 months",
            8: "8: Delay 8 months"
        }
        pay_0 = st.selectbox("Repayment Status", options=list(pay_0_options.keys()), 
                             format_func=lambda x: pay_0_options[x], help="PAY_0")

    if st.button("Predict Default Risk"):

        input_data = pd.DataFrame({
            "LIMIT_BAL": [limit_bal],
            "AGE": [age],
            "BILL_AMT1": [bill_amt1],
            "PAY_AMT1": [pay_amt1],
            "SEX": [sex],
            "EDUCATION": [education],
            "MARRIAGE": [marriage],
            "PAY_0": [pay_0]
        })

        prob = model.predict_proba(input_data)[0][1]
        risk = assign_risk(prob, pay_0=pay_0)
        
        # Store in session state for visualization page
        st.session_state['last_prediction'] = {
            'prob': prob,
            'risk': risk,
            'pay_0': pay_0,
            'input_data': input_data,
            'mode': 'single'
        }

        st.subheader("Prediction Result")
        
        # Compact result display
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Probability", f"{prob:.1%}")
        with col2:
            st.metric("Risk Category", risk.split()[0] + " " + risk.split()[1])
        with col3:
            st.metric("Risk Score", f"{int(prob * 100)}/100")
        
        # Simple progress bar for visualization
        st.progress(float(prob), text=f"Default Risk: {prob:.1%}")

        # -------------------------------
        # SHAP Explainability
        # -------------------------------
        st.subheader("Top Risk Drivers")

        # Use TreeExplainer on the classifier inside the pipeline
        classifier = model.named_steps['classifier']
        explainer = shap.TreeExplainer(classifier)
        
        # Preprocess the input data to get the feature matrix
        preprocessed_data = model.named_steps['preprocessing'].transform(input_data)
        
        # Convert to dense numpy array if sparse and ensure correct dtype
        if hasattr(preprocessed_data, 'toarray'):
            preprocessed_data = preprocessed_data.toarray()
        preprocessed_data = np.asarray(preprocessed_data, dtype=np.float64)
        
        shap_values = explainer.shap_values(preprocessed_data)
        
        # Get feature names after preprocessing
        preprocessor = model.named_steps['preprocessing']
        feature_names = []
        for name, transformer, columns in preprocessor.transformers_:
            if name == 'num':
                feature_names.extend(columns)
            elif name == 'cat':
                # Get one-hot encoded feature names
                encoder = transformer.named_steps['encoder']
                cat_features = encoder.get_feature_names_out(columns)
                feature_names.extend(cat_features)
        
        # For binary classification, use SHAP values for class 1 (default)
        shap_values_class1 = shap_values[1] if isinstance(shap_values, list) else shap_values
        
        shap_df = pd.DataFrame({
            "Feature": feature_names,
            "Impact": shap_values_class1[0]
        }).sort_values(by="Impact", key=abs, ascending=False)

        st.bar_chart(shap_df.set_index("Feature").head(5))

# ==========================================================
# 2️⃣ BULK CSV UPLOAD
# ==========================================================
elif section == "Bulk CSV Upload":

    st.subheader("Upload CSV File")

    uploaded_file = st.file_uploader(
        "Upload customer data CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        try:
            probs = model.predict_proba(df)[:, 1]

            df["Probability_of_Default"] = probs
            # Apply risk category with PAY_0 override if available
            if 'PAY_0' in df.columns:
                df["Risk_Category"] = df.apply(
                    lambda row: assign_risk(row["Probability_of_Default"], pay_0=row.get("PAY_0")), 
                    axis=1
                )
            else:
                df["Risk_Category"] = df["Probability_of_Default"].apply(assign_risk)

            st.success("Prediction completed successfully.")
            
            # Store bulk results in session state
            st.session_state['bulk_prediction'] = df.copy()
            st.session_state['last_prediction'] = {'mode': 'bulk'}
            
            # Simple summary
            total = len(df)
            high_risk = len(df[df["Risk_Category"].str.contains("High")])
            st.info(f"Processed {total} customers. High Risk: {high_risk} ({high_risk/total*100:.1f}%)")
            
            # Data preview
            st.subheader("Results Preview")
            st.dataframe(df.head(10))
            
            # Download button
            csv_output = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Results CSV",
                data=csv_output,
                file_name="default_predictions.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error("Error processing file. Please ensure required columns match training data.")
            st.write(e)

# ==========================================================
# 3️⃣ PREDICTION VISUALIZATION
# ==========================================================
elif section == "Prediction Visualization":
    st.subheader("📊 Prediction Visualization")
    
    if 'last_prediction' not in st.session_state:
        st.info("Make a prediction first using 'Single Customer Prediction' or 'Bulk CSV Upload' mode.")
    else:
        mode = st.session_state['last_prediction'].get('mode', 'single')
        
        if mode == 'single':
            # Single Customer Prediction Visualization
            pred = st.session_state['last_prediction']
            prob = pred['prob']
            risk = pred['risk']
            
            # Compact metrics row
            m1, m2, m3 = st.columns(3)
            m1.metric("Default Probability", f"{prob:.2%}")
            m2.metric("No Default", f"{1-prob:.2%}")
            m3.metric("Risk Score", f"{int(prob * 100)}/100")
            
            # Risk Gauge Chart
            st.markdown("**Risk Gauge**")
            fig, ax = plt.subplots(figsize=(6, 1.2))
            
            gradient = np.linspace(0, 1, 100).reshape(1, -1)
            ax.imshow(gradient, aspect='auto', cmap='RdYlGn_r', extent=[0, 1, 0, 1])
            ax.axvline(x=0.3, color='white', linewidth=1.5, linestyle='--', alpha=0.9)
            ax.axvline(x=0.6, color='white', linewidth=1.5, linestyle='--', alpha=0.9)
            ax.scatter([prob], [0.5], s=200, c='black', marker='|', zorder=5, linewidths=2)
            ax.text(prob, 0.9, f'{prob:.0%}', ha='center', fontsize=9, fontweight='bold')
            ax.text(0.15, -0.4, 'LOW', ha='center', fontsize=8, color='green', fontweight='bold')
            ax.text(0.45, -0.4, 'MED', ha='center', fontsize=8, color='orange', fontweight='bold')
            ax.text(0.8, -0.4, 'HIGH', ha='center', fontsize=8, color='red', fontweight='bold')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            
            st.pyplot(fig)
            plt.close()
            
            # Risk category indicator
            if "High" in risk:
                st.error(f"🔴 {risk}")
            elif "Medium" in risk:
                st.warning(f"🟡 {risk}")
            else:
                st.success(f"🟢 {risk}")
                
        elif mode == 'bulk':
            # Bulk Upload Visualization
            if 'bulk_prediction' not in st.session_state:
                st.info("No bulk prediction data found. Please upload a CSV file first.")
            else:
                df = st.session_state['bulk_prediction']
                
                # Summary metrics
                total = len(df)
                high_risk = len(df[df["Risk_Category"].str.contains("High")])
                medium_risk = len(df[df["Risk_Category"].str.contains("Medium")])
                avg_prob = df["Probability_of_Default"].mean()
                
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total", total)
                c2.metric("High Risk", f"{high_risk} ({high_risk/total*100:.0f}%)")
                c3.metric("Medium Risk", f"{medium_risk} ({medium_risk/total*100:.0f}%)")
                c4.metric("Avg Prob", f"{avg_prob:.1%}")
                
                # Two column layout for charts
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Risk Distribution**")
                    risk_counts = df["Risk_Category"].value_counts()
                    colors_map = {'High Risk 🔴': '#e74c3c', 'Medium Risk 🟡': '#f39c12', 'Low Risk 🟢': '#27ae60'}
                    chart_colors = [colors_map.get(r, '#3498db') for r in risk_counts.index]
                    
                    fig, ax = plt.subplots(figsize=(5, 3))
                    bars = ax.barh(risk_counts.index, risk_counts.values, color=chart_colors)
                    ax.set_xlabel('Count')
                    
                    for bar in bars:
                        width = bar.get_width()
                        ax.text(width, bar.get_y() + bar.get_height()/2, 
                               f' {int(width)}', ha='left', va='center', fontsize=8)
                    
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    st.pyplot(fig)
                    plt.close()
                
                with col2:
                    st.markdown("**Probability Histogram**")
                    fig2, ax2 = plt.subplots(figsize=(5, 3))
                    ax2.hist(df["Probability_of_Default"], bins=15, color='#3498db', edgecolor='white', alpha=0.7)
                    ax2.axvline(x=0.3, color='green', linestyle='--', linewidth=1, label='30%')
                    ax2.axvline(x=0.6, color='red', linestyle='--', linewidth=1, label='60%')
                    ax2.set_xlabel('Probability')
                    ax2.set_ylabel('Count')
                    ax2.legend(fontsize=7)
                    ax2.spines['top'].set_visible(False)
                    ax2.spines['right'].set_visible(False)
                    st.pyplot(fig2)
                    plt.close()

