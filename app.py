import streamlit as st
import pandas as pd
import pickle
from  io import BytesIO
import plotly.express as px
model=pickle.load(open('model.pkl','rb'))
scaler=pickle.load(open('scaler.pkl','rb'))

st.set_page_config(
    page_title='Credit Card Fraud Detector',
    page_icon="💳",
    layout='wide'
)

st.markdown("""
<style>

/* =========================
   Main Background
========================= */

.stApp {
    background: linear-gradient(to right, #f8fbff, #eef4ff);
}


/* Main Text */

.stApp p,
.stApp label {
    color:#111827 !important;
}


/* Title */

h1 {
    color:#0F172A !important;
    text-align:center;
    font-weight:700;
    margin-top:20px;
    margin-bottom:15px;
}


/* Sub Headers */

h2,h3 {
    color:#1E3A8A !important;
}


/* Caption */

.stCaption {
    color:#374151 !important;
}


/* =========================
   Sidebar
========================= */

section[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#0F172A,#1E3A8A);
}


section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color:white !important;
}



/* =========================
   Metric Cards
========================= */

div[data-testid="stMetric"] {

    background:white;
    padding:15px;
    border-radius:12px;
    border:1px solid #dbeafe;
    box-shadow:0 4px 12px rgba(0,0,0,0.08);

}


div[data-testid="stMetric"] label {
    color:#374151 !important;
}


div[data-testid="stMetric"] div {
    color:#0F172A !important;
}



/* =========================
   Buttons
========================= */

.stButton>button,
.stDownloadButton>button {

    width:100%;
    border-radius:10px;
    border:none;
    background:#2563EB;
    color:white !important;
    font-weight:bold;
    padding:0.6rem;

}


.stButton>button:hover,
.stDownloadButton>button:hover {

    background:#1D4ED8;

}



/* =========================
   File Uploader
========================= */

section[data-testid="stFileUploader"] {
    background:white;
    border:2px dashed #2563EB;
    border-radius:12px;
    padding:15px;
    box-shadow:0 4px 12px rgba(0,0,0,0.08);
}


/* Hover Effect */
section[data-testid="stFileUploader"]:hover {
    border-color:#1D4ED8;
    box-shadow:0 8px 20px rgba(37,99,235,0.25);
    transform:scale(1.01);
    transition:0.3s ease;
}


section[data-testid="stFileUploader"] label {
    color:#1E3A8A !important;
    font-weight:700;
}


section[data-testid="stFileUploader"] button {

    background:#2563EB !important;
    color:white !important;
    border-radius:10px;
    font-weight:bold;

}


section[data-testid="stFileUploader"] button:hover {

    background:#1D4ED8 !important;

}

/* =========================
   Alert
========================= */

div[data-testid="stAlert"] {

    border-radius:10px;

}



/* =========================
   Dataframe
========================= */

div[data-testid="stDataFrame"] * {

    color:#111827 !important;

}



/* =========================
   Layout
========================= */

div.block-container {

    padding-top:2rem !important;
    padding-bottom:2rem;

}


</style>
""", unsafe_allow_html=True)


st.title("💳 Credit Card Fraud Detection")
st.markdown("""
<h4 style='text-align:center;
color:#4B5563;
font-weight:400;
margin-top:-10px;
margin-bottom:25px;'>
Detect fraudulent credit card transactions using a Random Forest Machine Learning model.
</h4>
""", unsafe_allow_html=True)


st.divider()
st.caption("Machin Learning Powered Fraud Detection using Random Forest Classifier")
st.write("Upload a CSV or Excel  file containing credit card transactions to detect fraudulent transactions.")


uploaded_file=st.file_uploader(
    'Upload Transaction File',
    type=['csv','xlsx']
)

if uploaded_file is not None:
    if uploaded_file.name.endswith('.csv'):
        df=pd.read_csv(uploaded_file)

    else:
        
        df=pd.read_excel(uploaded_file)


    st.success("✅ File uploaded successfully!")




    
    #preview
    st.subheader("📄 Uploaded Transaction Preview")
    st.dataframe(df.head(),
                use_container_width=True,
                 hide_index=True)
    st.divider()
    #validate columns
    required_columns = [
    'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8',
    'V9', 'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16',
    'V17', 'V18', 'V19', 'V20', 'V21', 'V22', 'V23', 'V24',
    'V25', 'V26', 'V27', 'V28', 'Amount'
    ]


    missing=[col for col in required_columns if col not in df.columns]

    if missing:
        st.error(f"Missing Columns: {missing}")
        st.stop()

    #Scaling
    prediction_data=df.copy()

    prediction_data[['Time','Amount']]=scaler.transform(
        prediction_data[['Time','Amount']]
    )

    #Prediction
    predictions=model.predict(prediction_data)
    df['Prediction']=predictions

   
    #prediction probability
    probabilities=model.predict_proba(prediction_data)

    df['Confidence (%)']=(
        probabilities.max(axis=1)*100).round(2)
    

    
    

    df['Prediction']=df['Prediction'].map({
        0:'Legitimate',
        1:'Fraud'
    })


   

    total_transactions=len(df)
    fraud_count=(df['Prediction']=='Fraud').sum()
    legit_count=(df['Prediction']=='Legitimate').sum()


    st.success("✅ Prediction completed successfully!")
    st.info(f"Detected {fraud_count} fraudulent transactions out of {total_transactions} transactions.")

    st.divider()
    
    col1,col2,col3=st.columns(3)

    with col1:
        st.metric("📄 Total Transactions ",total_transactions)

    with col2:
        st.metric("🟢 Legitimate",legit_count)

    with col3:
        st.metric("🔴 Fraud",fraud_count)


    st.divider()

    st.subheader("📊 Prediction Distribution")

    chart_data=pd.DataFrame({
        'Category':['Legitimate','Fraud'],
        'Count':[legit_count,fraud_count]
    })
    
    fig = px.pie(
    chart_data,
    names="Category",
    values="Count",
    color="Category",
    color_discrete_map={
        "Legitimate": "#22C55E",
        "Fraud": "#EF4444"
    },
    hole=0.45
    )

    fig.update_traces(textinfo="percent+label")

    st.plotly_chart(fig, use_container_width=True)

    
    st.subheader("📋 Prediction Results")
    st.dataframe(df,
               use_container_width=True,
                hide_index=True) 
    st.divider()
    st.subheader('🚨 Detected Fraud Transactions')

    fraud_df=df[df['Prediction']=='Fraud']

    if len(fraud_df) >0:
        st.dataframe(
        fraud_df,
        use_container_width=True,
    hide_index=True)
    else:
        
         st.success("🎉 No fraudulent transactions detected.")
    

    csv=df.to_csv(index=False).encode('utf-8')

    st.download_button(
       label="📄Download Predictions",
       data=csv,
       file_name='fraud_predictions.csv',
       mime='text/csv')

    output = BytesIO()

    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(
            writer,
            index=False,
            sheet_name='Predictions'
        )

    excel_data = output.getvalue()

    st.download_button(
        label="📄Download Predictions (Excel)",
        data=excel_data,
        file_name='fraud_predictions.xlsx',
        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )

 
       

st.sidebar.title("💳 Credit Card Fraud Detection")
st.sidebar.markdown("""
### About

This application detects fraudulent credit card transactions using a Machine Learning model.

### 📂 Supported Files

- CSV (.csv)
- Excel (.xlsx)

### 🤖 Prediction

- 🟢 Legitimate
- 🔴 Fraud
""")

st.sidebar.divider()
st.sidebar.caption('Developed by Vishal Shekhar')