import streamlit as st
import pandas as pd
import sqlite3
import pickle
import numpy as np

# 1. UI Configuration
st.set_page_config(page_title="RiskLens Analytics", page_icon="", layout="wide")

# Minimalist styling tweak
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# 2. Helpers & Data Loading
def format_number(num):
    """Formats large numbers into clean UI strings (e.g., 1.5M, 32.5B)"""
    if pd.isna(num):
        return "0"
    if num >= 1e9:
        return f"${num / 1e9:.1f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"${num / 1e3:.1f}K"
    return str(int(num))

@st.cache_resource
def load_ml_artifacts():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('model_columns.pkl', 'rb') as f:
        cols = pickle.load(f)
    return model, scaler, cols

model, scaler, model_columns = load_ml_artifacts()

@st.cache_data
def run_query(query, params=None):
    with sqlite3.connect('risklens.db') as conn:
        return pd.read_sql(query, conn, params=params)

# 3. Fetch Filter Options from Database
years_df = run_query("SELECT DISTINCT SUBSTR(issue_date, -4) AS year FROM loans WHERE issue_date IS NOT NULL ORDER BY year DESC")
terms_df = run_query("SELECT DISTINCT term_months FROM loans ORDER BY term_months")
purposes_df = run_query("SELECT DISTINCT purpose FROM loans ORDER BY purpose")
regions_df = run_query("SELECT DISTINCT region FROM customers ORDER BY region")

# --- FIX: Move 'other' to the bottom of the purposes list ---
purpose_list = purposes_df['purpose'].tolist()
if 'other' in purpose_list:
    purpose_list.remove('other')
    purpose_list.append('other')

# 4. Main Header
st.title("RiskLens")
st.caption("End-to-end credit risk pipeline monitoring portfolio health and predicting applicant default probability.")
st.divider()

# 5. Dashboard Tabs
tab1, tab2 = st.tabs(["Portfolio Overview", "Applicant Scoring"])

# --- TAB 1: SQL Analytics (Live & Filtered) ---
with tab1:
    st.subheader("Portfolio Filters")
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    
    with f_col1:
        sel_year = st.selectbox("Issue Year", ["All"] + years_df['year'].tolist())
    with f_col2:
        sel_term = st.selectbox("Loan Term", ["All"] + terms_df['term_months'].tolist())
    with f_col3:
        sel_purpose = st.selectbox("Purpose", ["All"] + purpose_list) # Uses sorted list
    with f_col4:
        sel_region = st.selectbox("Region", ["All"] + regions_df['region'].tolist())

    conditions = []
    params = []
    if sel_year != "All":
        conditions.append("l.issue_date LIKE ?")
        params.append(f"%{sel_year}")
    if sel_term != "All":
        conditions.append("l.term_months = ?")
        params.append(sel_term)
    if sel_purpose != "All":
        conditions.append("l.purpose = ?")
        params.append(sel_purpose)
    if sel_region != "All":
        conditions.append("c.region = ?")
        params.append(sel_region)

    where_clause = " AND ".join(conditions) if conditions else "1=1"
    params = tuple(params)

    st.divider()
    st.subheader("High-Level Metrics")
    
    kpi_query = f"""
    SELECT 
        COUNT(l.loan_id) as total_loans,
        SUM(l.loan_amnt) as total_value,
        ROUND(100.0 * SUM(CASE WHEN ls.status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END) / COUNT(l.loan_id), 2) AS default_rate
    FROM loans l
    JOIN loan_status ls ON l.loan_id = ls.loan_id
    JOIN customers c ON l.customer_id = c.customer_id
    WHERE {where_clause}
    """
    kpi_data = run_query(kpi_query, params).iloc[0]
    
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric(label="Total Analyzed Loans", value=format_number(kpi_data['total_loans']).replace('$', ''))
    kpi2.metric(label="Average Default Rate", value=f"{kpi_data['default_rate']}%" if pd.notna(kpi_data['default_rate']) else "0%")
    kpi3.metric(label="Total Portfolio Value", value=format_number(kpi_data['total_value']))
    
    st.divider()
    st.subheader("Regional Risk Distribution")
    
    region_query = f"""
    SELECT 
        c.region,
        COUNT(l.loan_id) AS total_loans,
        ROUND(100.0 * SUM(CASE WHEN ls.status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END) / COUNT(l.loan_id), 2) AS default_rate_pct
    FROM customers c
    JOIN loans l ON c.customer_id = l.customer_id
    JOIN loan_status ls ON l.loan_id = ls.loan_id
    WHERE {where_clause}
    GROUP BY c.region
    HAVING total_loans > 50 
    ORDER BY default_rate_pct DESC
    LIMIT 15;
    """
    df_risk = run_query(region_query, params)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(df_risk, use_container_width=True, hide_index=True)
    with col2:
        if not df_risk.empty:
            st.bar_chart(data=df_risk.set_index('region')['default_rate_pct'], color="#4F46E5")
        else:
            st.info("Not enough data matches the selected filters to generate a regional chart.")

# --- TAB 2: ML Inference ---
with tab2:
    st.subheader("Score New Loan Applicant")
    
    with st.form("applicant_form", border=True):
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            loan_amnt = st.number_input("Loan Amount ($)", min_value=1000, max_value=50000, value=15000, step=500)
            int_rate = st.number_input("Interest Rate (%)", min_value=5.0, max_value=30.0, value=12.5, step=0.1)
        
        with col_b:
            annual_inc = st.number_input("Annual Income ($)", min_value=10000, max_value=500000, value=65000, step=1000)
            emp_length = st.number_input("Employment Length (Years)", min_value=0, max_value=40, value=5, step=1)
            
        with col_c:
            home_ownership = st.selectbox("Home Ownership", ["MORTGAGE", "RENT", "OWN"])
            app_purpose = st.selectbox("Loan Purpose", purpose_list if purpose_list else ["debt_consolidation", "credit_card", "other"]) # Uses sorted list
            
        submit = st.form_submit_button("Generate Risk Score", type="primary", use_container_width=True)
        
    if submit:
        input_data = pd.DataFrame(columns=model_columns)
        input_data.loc[0] = 0
        
        input_data['loan_amnt'] = loan_amnt
        input_data['int_rate'] = int_rate
        input_data['annual_inc'] = annual_inc
        input_data['emp_length'] = emp_length
        input_data['loan_to_income'] = loan_amnt / (annual_inc + 1)
        
        if f'home_ownership_{home_ownership}' in input_data.columns:
            input_data[f'home_ownership_{home_ownership}'] = 1
        if f'purpose_{app_purpose}' in input_data.columns:
            input_data[f'purpose_{app_purpose}'] = 1
            
        scaled_input = scaler.transform(input_data)
        prob = model.predict_proba(scaled_input)[0][1]
        
        st.divider()
        
        # --- NEW: Result Layout with Feature Interpretability ---
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            st.subheader("Prediction")
            if prob > 0.6:
                st.error(f"⚠️ High Risk\n\n**{prob*100:.1f}% probability**")
            elif prob > 0.4:
                st.warning(f"⚠️ Moderate Risk\n\n**{prob*100:.1f}% probability**")
            else:
                st.success(f"✅ Low Risk\n\n**{prob*100:.1f}% probability**")
                
        with res_col2:
            st.subheader("Top Risk Drivers")
            # Calculate the local log-odds contribution of each feature
            contributions = model.coef_[0] * scaled_input[0]
            
            # Create a dataframe of the top 5 most impactful features for this specific person
            impact_df = pd.DataFrame({
                'Feature': model_columns,
                'Impact': contributions
            })
            
            # Filter out zero-impact dummy variables and take the absolute top 5 drivers
            impact_df['Abs_Impact'] = impact_df['Impact'].abs()
            top_drivers = impact_df[impact_df['Impact'] != 0].sort_values(by='Abs_Impact', ascending=False).head(5)
            
            # Clean up the feature names for the UI
            top_drivers['Feature'] = top_drivers['Feature'].str.replace('_', ' ').str.title()
            
            # Plot the bar chart
            st.bar_chart(top_drivers.set_index('Feature')['Impact'], color="#ef4444")
            st.caption("*Positive values increase default risk; negative values decrease it.*")