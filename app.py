import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader
import re

st.set_page_config(page_title="AI Resume ATS Matcher", page_icon="🎯", layout="wide")

# PDF se text extract karne ka function
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# Common tech & soft skills list keyword matching ke liye
SKILLS_DB = [
    "python", "java", "c++", "sql", "machine learning", "deep learning", "nlp",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "streamlit",
    "git", "github", "docker", "aws", "azure", "power bi", "tableau", "excel",
    "html", "css", "javascript", "react", "node.js", "flask", "fastapi",
    "data analysis", "statistics", "communication", "problem solving", "agile"
]

def extract_skills(text):
    text_lower = text.lower()
    found = set()
    for skill in SKILLS_DB:
        if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
            found.add(skill.upper() if len(skill) <= 3 else skill.title())
    return found

st.title("🎯 AI Resume & Job Description ATS Matcher")
st.write("Upload your Resume (PDF) and paste the target Job Description to calculate your **ATS Compatibility Score** and find missing keywords.")

col1, col2 = st.columns(2)

with col1:
    uploaded_resume = st.file_uploader("📄 Upload Your Resume (PDF)", type=["pdf"])

with col2:
    job_description = st.text_area("💼 Paste Job Description (JD):", height=200, placeholder="Paste the job requirements, skills, and role description here...")

if st.button("Analyze ATS Score 🚀", use_container_width=True):
    if uploaded_resume is None or job_description.strip() == "":
        st.warning("Please upload a PDF resume and paste a job description first!")
    else:
        resume_text = extract_text_from_pdf(uploaded_resume)
        
        if resume_text.strip() == "":
            st.error("Could not extract text from this PDF. Please upload a text-based PDF.")
        else:
            # TF-IDF + Cosine Similarity se Match Score nikalna
            vectorizer = TfidfVectorizer(stop_words='english')
            vectors = vectorizer.fit_transform([resume_text, job_description])
            similarity_score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
            ats_percentage = round(similarity_score * 100, 2)

            # Skills comparison
            resume_skills = extract_skills(resume_text)
            jd_skills = extract_skills(job_description)
            matched_skills = sorted(list(resume_skills.intersection(jd_skills)))
            missing_skills = sorted(list(jd_skills - resume_skills))

            st.divider()
            st.subheader(f"📊 Your ATS Match Score: **{ats_percentage}%**")
            st.progress(min(int(ats_percentage), 100))

            if ats_percentage >= 70:
                st.success("🌟 **Great Match!** Your resume aligns strongly with this job description.")
            elif ats_percentage >= 40:
                st.info("👍 **Moderate Match:** Adding a few missing keywords from the JD can boost your score.")
            else:
                st.error("⚠️ **Low Match:** Tailor your resume with relevant skills and keywords from the JD.")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### ✅ Matched Skills")
                if matched_skills:
                    st.write(", ".join([f"`{s}`" for s in matched_skills]))
                else:
                    st.write("No exact skills matched from the predefined list.")

            with c2:
                st.markdown("### ❌ Missing Keywords (Add to Resume)")
                if missing_skills:
                    st.write(", ".join([f"`{s}`" for s in missing_skills]))
                else:
                    st.write("You have all the key skills mentioned in the JD!")