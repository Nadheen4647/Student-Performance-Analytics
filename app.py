import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(page_title="Student Performance Analytics", page_icon="🎓", layout="centered")

st.title("🎓 Student Performance Analytics")
st.caption("Powered by the Random Forest Classifier Algorithm")
st.write("---")

# ----------------------------
# Load Dataset & Cache Training
# ----------------------------
@st.cache_data
def load_and_prep_data():
    # Load original dataset
    data = pd.read_csv("student-por.csv")
    
    # Define Target variable (Pass if G3 score is 10 or higher)
    data["Result"] = (data["G3"] >= 10).astype(int)
    
    # Store training feature list before dummy encoding to align input dataframe
    raw_features = data.drop(["G3", "Result"], axis=1)
    
    # Standard dummy encoding for categoricals
    processed_data = pd.get_dummies(data, drop_first=True)
    return processed_data, raw_features

df, raw_features_df = load_and_prep_data()

X = df.drop(["G3", "Result"], axis=1)
y = df["Result"]

@st.cache_resource
def train_rf_model(_X, _y):
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(_X, _y)
    return rf

model = train_rf_model(X, y)

# ----------------------------
# Categorized User Inputs (Pure Python Layout)
# ----------------------------
st.header("📋 Student Profile Evaluation Data")

# Category 1: Academic Scores & Attendance
with st.container(border=True):
    st.write("📝 **Academic History & Attendance**")
    col1, col2, col3 = st.columns(3)
    with col1:
        G1 = st.slider("First Period Grade (G1)", 0, 20, 10)
    with col2:
        G2 = st.slider("Second Period Grade (G2)", 0, 20, 10)
    with col3:
        absences = st.slider("Total Semester Absences", 0, 50, 5)

# Category 2: Demographics & Family Status
with st.container(border=True):
    st.write("👤 **Demographics & Home Environment**")
    col1, col2, col3 = st.columns(3)
    with col1:
        gender_input = st.selectbox("Gender", ["Female", "Male"])
    with col2:
        address_input = st.selectbox("Area Type", ["Urban", "Rural"])
    with col3:
        famsize_input = st.selectbox("Family Size", ["Greater than 3 members", "Less than or equal to 3"])

# Category 3: Study Habits & Institutional Support
with st.container(border=True):
    st.write("📚 **Study Habits & Academic Support**")
    col1, col2, col3 = st.columns(3)
    with col1:
        studytime_input = st.selectbox("Weekly Study Time", ["<2 hours", "2 to 5 hours", "5 to 10 hours", ">10 hours"])
    with col2:
        schoolsup_input = st.selectbox("Extra School Support", ["No", "Yes"])
    with col3:
        famsup_input = st.selectbox("Family Educational Support", ["Yes", "No"])

# ----------------------------
# Data Transformation Pipeline
# ----------------------------

# 1. Start with a single-row dictionary containing default template values for categorical strings
input_dict = {col: raw_features_df[col].iloc[0] for col in raw_features_df.columns}

# 2. Inject user-selected values into the dictionary matching dataset string standards
input_dict["G1"] = G1
input_dict["G2"] = G2
input_dict["absences"] = absences
input_dict["sex"] = "F" if gender_input == "Female" else "M"
input_dict["address"] = "U" if address_input == "Urban" else "R"
input_dict["famsize"] = "GT3" if famsize_input == "Greater than 3 members" else "LE3"
input_dict["schoolsup"] = schoolsup_input.lower()
input_dict["famsup"] = famsup_input.lower()

# Map descriptive study timeframe to raw integers required by dataset definition
study_mapping = {"<2 hours": 1, "2 to 5 hours": 2, "5 to 10 hours": 3, ">10 hours": 4}
input_dict["studytime"] = study_mapping[studytime_input]

# 3. Process categorical strings into standard dummy structure matching X columns
user_df = pd.DataFrame([input_dict])
user_processed = pd.get_dummies(user_df)

# 4. Fill missing dummy structural tracks with 0 to match identical shape of model dimensions
sample = pd.DataFrame(0, index=[0], columns=X.columns)
for col in user_processed.columns:
    if col in sample.columns:
        sample[col] = user_processed[col]

# ----------------------------
# Inference & Metrics Display
# ----------------------------
st.write("")
if st.button("🚀 Run Risk Analysis", use_container_width=True):
    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0]

    st.write("---")
    st.subheader("Analysis Evaluation")

    if prediction == 1:
        st.success("### 🎉 Prediction Status: Student is Predicted to PASS")
        
        m_col1, m_col2 = st.columns(2)
        m_col1.metric(label="Target Forecast", value="Pass Matrix")
        m_col2.metric(label="System Confidence", value=f"{probability[1]*100:.2f}%")
    else:
        st.error("### ⚠️ Prediction Status: Student is Predicted to FAIL")
        
        m_col1, m_col2 = st.columns(2)
        m_col1.metric(label="Target Forecast", value="Academic Risk / Fail")
        m_col2.metric(label="System Confidence", value=f"{probability[0]*100:.2f}%")