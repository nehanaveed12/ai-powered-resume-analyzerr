# streamlit_resume_analyzer.py
# AI-Powered Resume Analyzer - Starter app
# Requirements: streamlit, numpy, pandas, scikit-learn, sentence-transformers, python-docx, PyPDF2

import streamlit as st
from io import BytesIO
import re
import os
import base64
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Resume file parsing
import docx
from PyPDF2 import PdfReader

# Sentence transformer for semantic matching
from sentence_transformers import SentenceTransformer

# -----------------------
# Helpers & constants
# -----------------------

SKILLS = [
    # Core technical
    "python", "java", "c++", "c#", "javascript", "typescript", "go", "ruby",
    "sql", "nosql", "mongodb", "postgresql", "mysql", "oracle",
    "html", "css", "react", "angular", "vue", "django", "flask", "fastapi",
    "node.js", "express", "aws", "gcp", "azure", "docker", "kubernetes",
    "git", "linux", "bash", "powershell",
    # Data & ML
    "machine learning", "deep learning", "nlp", "computer vision", "pandas", "numpy",
    "scikit-learn", "tensorflow", "keras", "pytorch", "data analysis", "data engineering",
    "etl", "big data", "spark", "hadoop", "hive",
    # DevOps / testing
    "ci/cd", "jenkins", "circleci", "pytest", "unit testing", "integration testing",
    # Cloud / infra
    "infrastructure as code", "terraform", "ansible", "cloud architecture",
    # Product / soft
    "project management", "agile", "scrum", "kanban", "communication",
    "leadership", "teamwork", "problem solving", "presentation", "stakeholder management",
    # Design / analytics
    "ui/ux", "figma", "adobe xd", "excel", "power bi", "tableau", "qlik",
    # Security
    "cybersecurity", "penetration testing", "networking", "firewall",
    # Mobile
    "android", "ios", "react native", "flutter",
    # Other common keywords
    "api development", "rest api", "graphql", "microservices", "containerization",
    "performance tuning", "optimization", "automation", "scrum master", "product owner"
]

ACTION_VERBS = [
    "led", "designed", "built", "implemented", "optimized", "improved", "developed",
    "automated", "reduced", "increased", "created", "managed", "delivered", "supported"
]

# -----------------------
# Streamlit caching
# -----------------------

@st.cache_resource
def load_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    return model

@st.cache_data
def embed_texts(texts, model_name: str = "all-MiniLM-L6-v2"):
    model = load_embedding_model(model_name)
    if isinstance(texts, str):
        texts = [texts]
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings

# -----------------------
# File parsers
# -----------------------

def extract_text_from_pdf(file_like) -> str:
    try:
        reader = PdfReader(file_like)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        return ""


def extract_text_from_docx(file_like) -> str:
    try:
        # python-docx accepts a path or a file-like object (since v0.8.11)
        document = docx.Document(file_like)
        return "\n".join([p.text for p in document.paragraphs])
    except Exception as e:
        return ""


def extract_text_from_txt(file_like) -> str:
    try:
        raw = file_like.read()
        if isinstance(raw, bytes):
            raw = raw.decode(errors='ignore')
        return raw
    except Exception:
        return ""


def extract_text_from_upload(uploaded_file) -> str:
    if not uploaded_file:
        return ""
    file_type = uploaded_file.type
    uploaded_file.seek(0)
    if file_type == "application/pdf" or uploaded_file.name.lower().endswith('.pdf'):
        return extract_text_from_pdf(uploaded_file)
    elif file_type in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/msword"] or uploaded_file.name.lower().endswith('.docx') or uploaded_file.name.lower().endswith('.doc'):
        return extract_text_from_docx(uploaded_file)
    else:
        # try as txt
        return extract_text_from_txt(uploaded_file)

# -----------------------
# Text utilities
# -----------------------

def clean_text(t: str) -> str:
    if not t:
        return ""
    # basic cleaning
    t = t.replace('\r', '\n')
    t = re.sub(r'\n+', '\n', t)
    t = re.sub(r'[^\x00-\x7F]+',' ', t)  # remove non-ascii
    t = re.sub(r'\s+', ' ', t)
    t = t.strip()
    return t

# -----------------------
# Analysis core
# -----------------------

def section_checks(text: str):
    text_lower = text.lower()
    sections = {
        'experience': any(x in text_lower for x in ['experience', 'work experience', 'employment']),
        'education': any(x in text_lower for x in ['education', 'degree', 'bachelor', 'master', 'bs ', 'ms ']),
        'skills': 'skills' in text_lower,
        'projects': 'project' in text_lower
    }
    return sections


def compute_overall_match(resume_text: str, jd_text: str, model_name="all-MiniLM-L6-v2") -> float:
    if not resume_text or not jd_text:
        return 0.0
    embeddings = embed_texts([clean_text(resume_text), clean_text(jd_text)], model_name)
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(sim)


def skills_match(resume_text: str, jd_text: str, skills_list=SKILLS, model_name="all-MiniLM-L6-v2"):
    cleaned_resume = clean_text(resume_text)
    cleaned_jd = clean_text(jd_text)
    if not cleaned_jd:
        return {
            'required_skills': [],
            'matched_skills': [],
            'missing_skills': []
        }
    model = load_embedding_model(model_name)
    # embed resume and job description (as whole)
    resume_emb = model.encode(cleaned_resume, convert_to_numpy=True)
    jd_emb = model.encode(cleaned_jd, convert_to_numpy=True)

    # embed skills
    skill_embs = model.encode(skills_list, convert_to_numpy=True)

    # determine which skills are relevant to JD
    jd_sims = cosine_similarity([jd_emb], skill_embs)[0]  # similarity of jd to each skill
    relevant_idx = np.where(jd_sims >= 0.55)[0]  # threshold to consider skill required
    required_skills = [skills_list[i] for i in relevant_idx]

    # now check which of required skills appear in resume
    matched = []
    missing = []
    if len(required_skills) == 0:
        # fallback: take top 8 jd_sims as required
        top_idx = np.argsort(-jd_sims)[:8]
        required_skills = [skills_list[i] for i in top_idx]
        relevant_idx = top_idx

    for i in relevant_idx:
        skill = skills_list[i]
        skill_emb = skill_embs[i]
        sim_to_resume = cosine_similarity([resume_emb], [skill_emb])[0][0]
        if sim_to_resume >= 0.50:
            matched.append(skill)
        else:
            missing.append(skill)

    return {
        'required_skills': required_skills,
        'matched_skills': matched,
        'missing_skills': missing
    }


def compute_ats_score(file_name: str, resume_text: str):
    score = 0
    reasons = []
    # file type
    if file_name.lower().endswith('.docx') or file_name.lower().endswith('.pdf'):
        score += 30
    else:
        reasons.append('Use .docx or clean PDF for best ATS compatibility (avoid scanned images)')

    # sections
    sections = section_checks(resume_text)
    sec_count = sum(1 for v in sections.values() if v)
    score += (sec_count / len(sections)) * 50  # up to 50 points

    # length and readability
    words = len(resume_text.split()) if resume_text else 0
    if words >= 200 and words <= 900:
        score += 20
    elif words > 900:
        reasons.append('Resume looks long — consider shortening to 1-2 pages')
    else:
        reasons.append('Resume is short — add more details if you have relevant experience')

    return min(100, int(score)), reasons, sections


def suggest_improvements(resume_text: str, jd_text: str, skills_info: dict):
    suggestions = []
    # include missing skills
    if skills_info.get('missing_skills'):
        suggestions.append("Add or rephrase to highlight these missing skills: " + ", ".join(skills_info['missing_skills']))

    # action verbs
    found_action = any(any(av in resume_text.lower() for av in ACTION_VERBS) for av in ACTION_VERBS)
    if not found_action:
        suggestions.append("Use strong action verbs at the start of bullet points (e.g., Led, Designed, Implemented, Improved).")

    # structure
    secs = section_checks(resume_text)
    if not secs.get('skills'):
        suggestions.append("Add a dedicated 'Skills' section with bullet points or comma-separated keywords for easy ATS detection.")
    if not secs.get('experience'):
        suggestions.append("Add detailed work experience entries with company, title, duration and 2-4 bullet-point achievements each.")

    # keywords from JD
    if jd_text:
        # quick keyword extraction from JD - top nouns (very naive) by taking words longer than 3 chars
        words = re.findall(r"\b[a-zA-Z0-9#+-]{4,}\b", jd_text.lower())
        freq = pd.Series(words).value_counts().head(15)
        top = ', '.join(list(freq.index[:8]))
        suggestions.append(f"Make sure your resume contains the important keywords from JD such as: {top} (use truthful phrasing).")

    return suggestions

# -----------------------
# Streamlit UI
# -----------------------

st.set_page_config(page_title='AI Resume Analyzer — Starter', layout='wide', page_icon='🧾')

# custom CSS for nicer UI
st.markdown("""
<style>
    .header {
        background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
        padding: 24px;
        border-radius: 12px;
        color: white;
    }
    .card {
        background: #ffffff;
        padding: 18px;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    .small-muted { color: #6c6c6c; font-size: 13px }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="header"><h1 style="margin:0">AI-Powered Resume Analyzer</h1><p style="margin:0.15rem 0 0 0;">Upload resume → paste job description → get ATS & skills analysis</p></div>', unsafe_allow_html=True)
st.write('')

with st.sidebar:
    st.header('Quick settings')
    model_choice = st.selectbox('Embedding model (loads from Hugging Face)', ['all-MiniLM-L6-v2'], index=0)
    show_rewrites = st.checkbox('Enable rewrite suggestions (LLM required; not active by default)', value=False)
    st.markdown('---')
    st.markdown('Pro tip: For public deployment rename this file to `streamlit_app.py` for Streamlit Cloud.')

# Main layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    uploaded = st.file_uploader('Upload resume (.pdf / .docx / .txt)', type=['pdf', 'docx', 'doc', 'txt'])
    st.write('')
    jd_text = st.text_area('Paste job description (or copy-paste JD)', height=220)
    analyze_btn = st.button('Analyze Resume')
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader('Preview / Tips')
    st.markdown('* Supported formats: .docx and text-based .pdf are best. Avoid scanned PDFs (images).*')
    st.markdown('* Keep a separate "Skills" section for ATS (comma-separated keywords). *')
    st.markdown('* Use simple formatting — ATS prefer plain text over fancy layouts.*')
    st.markdown('</div>', unsafe_allow_html=True)

# Results area
if analyze_btn:
    with st.spinner('Extracting and analyzing...'):
        resume_text = extract_text_from_upload(uploaded) if uploaded else ''
        resume_text = clean_text(resume_text)
        jd_text_clean = clean_text(jd_text)

        # ATS score
        file_name = uploaded.name if uploaded else 'pasted_resume.txt'
        ats_score, ats_reasons, present_sections = compute_ats_score(file_name, resume_text)

        # overall match
        overall = compute_overall_match(resume_text, jd_text_clean, model_name=model_choice)

        # skills
        skills_info = skills_match(resume_text, jd_text_clean, SKILLS, model_name=model_choice)

        # suggestions
        suggestions = suggest_improvements(resume_text, jd_text_clean, skills_info)

    # display results
    st.markdown('---')
    r1, r2, r3 = st.columns([1,1.2,1])
    r1.metric('ATS compatibility', f"{ats_score}%")
    r2.metric('Skills match', f"{len(skills_info['matched_skills'])} / {len(skills_info['required_skills'])}", delta=f"{int(overall*100)}% similarity")
    r3.metric('Overall (semantic)', f"{int(overall*100)}%")

    # show details
    left, right = st.columns([2,1])
    with left:
        st.subheader('Detailed findings')
        st.write('**Detected sections:**')
        st.write(present_sections)
        st.write('')
        st.write('**Top suggestions:**')
        for s in suggestions:
            st.write('•', s)

        st.write('')
        st.subheader('Skills analysis')
        st.write('Required skills detected from JD:', ', '.join(skills_info['required_skills']) if skills_info['required_skills'] else '—')
        st.write('Matched in resume:', ', '.join(skills_info['matched_skills']) if skills_info['matched_skills'] else '—')
        st.write('Missing skills:', ', '.join(skills_info['missing_skills']) if skills_info['missing_skills'] else '—')

        if show_rewrites:
            st.info('Rewrite suggestions require hooking an LLM (OpenAI or similar). Currently this starter app does not call an external LLM.')

    with right:
        st.subheader('ATS reasons & quick fixes')
        if ats_reasons:
            for r in ats_reasons:
                st.write('•', r)
        else:
            st.write('Looks good — basic ATS best practices covered.')

        st.write('')
        st.subheader('Quick actions')
        if st.button('Download checklist (TXT)'):
            checklist = "ATS Checklist:\n"
            checklist += f"ATS score: {ats_score}%\nSections: {present_sections}\nMissing skills: {', '.join(skills_info['missing_skills'])}\nSuggestions:\n"
            checklist += '\n'.join(['- '+s for s in suggestions])
            b = checklist.encode('utf-8')
            st.download_button('Download .txt', data=b, file_name='resume_checklist.txt')

    st.markdown('---')
    st.subheader('Raw extracted resume text (first 1000 chars)')
    st.text_area('', value=(resume_text[:1000] + ('...' if len(resume_text)>1000 else '')), height=200)

    st.success('Analysis complete — tweak thresholds in code to match your domain.')

    st.markdown('---')
    st.write('Next steps:')
    st.write('- Add a larger skills list or load from a central taxonomy (e.g., O*NET or company skills CSV)')
    st.write('- Add an LLM integration to rewrite bullets and produce ATS-optimized bullet suggestions')
    st.write('- Add user accounts, save analyses, and allow download of rewritten resume')

    st.info('This is a starter app. I can help extend it (resume rewriting, GitHub setup, deployment).')

# footer
st.markdown('<div style="text-align:center; margin-top:30px;" class="small-muted">Made by Neha Naveed — Starter by your assistant. Rename to <code>streamlit_app.py</code> to deploy on Streamlit Cloud.</div>', unsafe_allow_html=True)
