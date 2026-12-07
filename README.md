# 🎯 AI Resume & Job Description ATS Matcher

**AI Resume ATS Matcher** is an intelligent Natural Language Processing (NLP) web application that evaluates how well a candidate's resume matches a target Job Description (JD). Built to help job seekers optimize their resumes for Applicant Tracking Systems (ATS), the tool parses uploaded PDF resumes, computes an overall compatibility score, and identifies matched and missing industry keywords in real time.

Powered by **Python**, **Scikit-Learn**, **PyPDF**, and **Streamlit**, the system converts both the resume text and job description into high-dimensional numerical vectors using **TF-IDF (Term Frequency-Inverse Document Frequency)** and calculates semantic alignment via **Cosine Similarity**. Alongside the percentage match score, a rule-based skill extraction engine highlights exact technical skill overlaps and recommends missing keywords to improve shortlisting chances.

## 🚀 How to Run Locally
1. Install dependencies: `pip install -r requirements.txt`
2. Launch the web app: `streamlit run app.py`