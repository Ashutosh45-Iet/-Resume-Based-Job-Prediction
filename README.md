# 📄 Resume Based Job Prediction

👉 **Live Demo:**  
https://resume9basedjobprediction.streamlit.app/

---

## 📌 Project Description

The **Resume Categorisation App** is a Machine Learning and Natural Language Processing (NLP) based application aimed at automatically classifying resumes into predefined job categories such as **Software Engineering, Data Science, Marketing, Finance, HR, Network Security**, and more.

With the increasing number of resumes submitted for job openings, manual screening and categorization have become challenging and time-consuming. This application helps recruiters and job seekers by analyzing resume content and predicting the most relevant job domain based on skills, experience, and keywords.

---

## 🚀 Key Features

- Upload resume in **PDF format**
- **Automatic text extraction** from resumes
- **Text preprocessing & cleaning**
- **TF-IDF vectorization**
- **Machine Learning model prediction**
- **Streamlit web-based interface**
- Real-time category prediction

---

## 🛠️ Technologies Used

- **Python 3.x**
- **Scikit-learn**
- **Pandas & NumPy**
- **Natural Language Processing (NLP)**
- **TF-IDF**
- **KNN / Random Forest / SVM**
- **Streamlit**
- **PyPDF**

---

## 📊 Dataset

The dataset consists of resumes labeled with their corresponding job categories such as:
---
🔗 Dataset Link (Kaggle)t**  
https://www.kaggle.com/datasets/jillanisofttech/updated-resume-dataset
- Software Engineer  
- Data Scientist  
- Web Developer  
- HR  
- Marketing Specialist  
- Network Security Engineer  
- Finance Analyst  

You can use any publicly available resume dataset or manually create one by labeling resumes into different categories.

---

## ⚙️ Model Architecture

### 1. Text Preprocessing
Includes:
- Tokenization  
- Stopword removal  
- Lowercasing  
- Stemming / Lemmatization  
- Special character removal  

### 2. Feature Extraction
- **TF-IDF Vectorizer** is used to convert resume text into numerical vectors.

### 3. Classification Models
- K-Nearest Neighbors (KNN)
- Random Forest Classifier
- Support Vector Machine (SVM)
- 
---

## 📈 Model Performance (Test Accuracy)

The following machine learning models were trained and evaluated on the test dataset. Their achieved accuracies are:

| Model                     | Accuracy |
|------|------|
| K-Nearest Neighbors (KNN) | **98.45%** |
| Logistic Regression       | **99.48%** |
| Random Forest Classifier  | **98.45%** |
| Support Vector Classifier (SVC) | **99.48%** |
| Multinomial Naive Bayes   | **97.93%** |
| One-Vs-Rest Classifier     | **98.45%** |

✅ **Best Performing Models:**  
- Logistic Regression – **99.48%**  
- Support Vector Classifier (SVC) – **99.48%**

---

## 🧪 How to Use

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Resume-Categorisation-App.git
