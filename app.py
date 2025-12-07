import os
import re
import pickle
import pandas as pd
import streamlit as st
from pypdf import PdfReader
import gdown

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Resume Job Prediction",
    page_icon="📄",
    layout="centered"
)

# ===============================
# GOOGLE DRIVE DOWNLOAD
# ===============================
MODEL_ID = "1XnVny4Xx3SwLtpByFoyvRnnoZlSza5fD"
TFIDF_ID = "1eOIEjUGPpJT7iAHY5fLMGnVvxR05puem"

MODEL_URL = f"https://drive.google.com/uc?id={MODEL_ID}"
TFIDF_URL = f"https://drive.google.com/uc?id={TFIDF_ID}"

MODEL_PATH = "model.pkl"
TFIDF_PATH = "tfidf.pkl"

# Download model
if not os.path.exists(MODEL_PATH):
    with st.spinner("📥 Downloading model..."):
        gdown.download(MODEL_URL, MODEL_PATH, quiet=False)

# Download vectorizer
if not os.path.exists(TFIDF_PATH):
    with st.spinner("📥 Downloading vectorizer..."):
        gdown.download(TFIDF_URL, TFIDF_PATH, quiet=False)

# Load models
word_vector = pickle.load(open(TFIDF_PATH, "rb"))
model = pickle.load(open(MODEL_PATH, "rb"))

# ===============================
# FUNCTIONS
# ===============================

def cleanResume(txt):
    txt = re.sub('http\\S+\\s', ' ', txt)
    txt = re.sub('RT|cc', ' ', txt)
    txt = re.sub('#\\S+\\s', ' ', txt)
    txt = re.sub('@\\S+', ' ', txt)
    txt = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"""), ' ', txt)
    txt = re.sub(r'[^\\x00-\\x7f]', ' ', txt)
    txt = re.sub('\\s+', ' ', txt)
    return txt.strip()


def extract_text_from_pdf(uploaded_file):
    text = ""
    try:
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    except:
        pass
    return text


category_mapping = {
    15: "Java Developer",
    23: "Testing",
    8: "DevOps Engineer",
    20: "Python Developer",
    24: "Web Designing",
    12: "HR",
    13: "Hadoop",
    3: "Blockchain",
    10: "ETL Developer",
    18: "Operations Manager",
    6: "Data Science",
    22: "Sales",
    16: "Mechanical Engineer",
    1: "Arts",
    7: "Database",
    11: "Electrical Engineering",
    14: "Health and fitness",
    19: "PMO",
    4: "Business Analyst",
    9: "DotNet Developer",
    2: "Automation Testing",
    17: "Network Security Engineer",
    21: "SAP Developer",
    5: "Civil Engineer",
    0: "Advocate",
}


def categorize_resumes(uploaded_files):
    results = []

    for uploaded_file in uploaded_files:
        if uploaded_file.name.endswith(".pdf"):

            text = extract_text_from_pdf(uploaded_file)

            if len(text.strip()) == 0:
                results.append({
                    "File Name": uploaded_file.name,
                    "Predicted Job": "No text found"
                })
                continue

            cleaned_resume = cleanResume(text)
            input_features = word_vector.transform([cleaned_resume])
            prediction_id = model.predict(input_features)[0]
            category_name = category_mapping.get(prediction_id, "Unknown")

            results.append({
                "File Name": uploaded_file.name,
                "Predicted Job": category_name
            })

    return pd.DataFrame(results)


# ===============================
# USER INTERFACE
# ===============================

st.markdown("""
<h1 style='text-align: center; color:#4F46E5;'>📄 Resume Based Job Prediction</h1>
<p style='text-align: center; color: gray; margin-top:-10px;'>
Upload your resume (PDF) and let the ML model predict your job role
</p>
<hr>
""", unsafe_allow_html=True)


uploaded_files = st.file_uploader(
    "📤 Upload one or more PDF resumes",
    type="pdf",
    accept_multiple_files=True
)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍 Predict Job Category"):

    if uploaded_files:

        with st.spinner("Analyzing resumes... ⏳"):
            results_df = categorize_resumes(uploaded_files)

        st.success("✅ Prediction Completed")

        st.markdown("### 📊 Prediction Results")
        st.dataframe(results_df, use_container_width=True)

        results_csv = results_df.to_csv(index=False).encode('utf-8')

        st.download_button(
            label="⬇ Download results as CSV",
            data=results_csv,
            file_name="Resume_Predictions.csv",
            mime="text/csv"
        )

    else:
        st.warning("⚠ Please upload at least one PDF file")


st.markdown("""
<hr>
<p style="text-align:center; color: gray;">
Made with ❤️ using Python, Machine Learning & Streamlit
</p>
""", unsafe_allow_html=True)
