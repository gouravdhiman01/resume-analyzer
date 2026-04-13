import os
import re
import json
import math
import string
import traceback
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from collections import Counter

# ── optional heavy deps ──────────────────────────────────────────────────────
try:
    import pdfplumber
    PDF_OK = True
except ImportError:
    PDF_OK = False

try:
    from docx import Document as DocxDocument
    DOCX_OK = True
except ImportError:
    DOCX_OK = False

try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    # ensure data present
    nltk.data.find("tokenizers/punkt")
    nltk.data.find("corpora/stopwords")
    nltk.data.find("corpora/wordnet")
    NLTK_OK = True
except Exception:
    NLTK_OK = False

# ── app setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024   # 5 MB
UPLOAD_FOLDER = "/tmp/resume_uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED_EXT = {"pdf", "docx", "txt"}

# ── skill taxonomy ───────────────────────────────────────────────────────────
SKILL_TAXONOMY = {
    "Programming Languages": [
        "python","java","javascript","typescript","c++","c#","c","ruby","go","rust",
        "kotlin","swift","scala","r","matlab","perl","php","dart","elixir","haskell"
    ],
    "Web Frameworks": [
        "react","angular","vue","nextjs","django","flask","fastapi","express","spring",
        "laravel","rails","asp.net","svelte","nuxt","gatsby","nestjs"
    ],
    "Data & ML": [
        "machine learning","deep learning","nlp","natural language processing",
        "computer vision","tensorflow","pytorch","keras","scikit-learn","pandas",
        "numpy","scipy","matplotlib","seaborn","huggingface","transformers",
        "xgboost","lightgbm","reinforcement learning","feature engineering",
        "data analysis","data science","statistics","regression","classification"
    ],
    "Cloud & DevOps": [
        "aws","azure","gcp","docker","kubernetes","terraform","ansible","jenkins",
        "github actions","ci/cd","linux","bash","shell scripting","nginx","redis",
        "prometheus","grafana","helm","argocd"
    ],
    "Databases": [
        "sql","mysql","postgresql","mongodb","sqlite","oracle","redis","elasticsearch",
        "cassandra","dynamodb","neo4j","firebase","supabase"
    ],
    "Tools & Practices": [
        "git","github","jira","agile","scrum","rest api","graphql","microservices",
        "system design","oop","tdd","bdd","unit testing","api testing","postman"
    ],
    "Soft Skills": [
        "leadership","communication","teamwork","problem solving","critical thinking",
        "project management","mentoring","collaboration","presentation","negotiation"
    ],
    "Domain Knowledge": [
        "finance","healthcare","e-commerce","blockchain","iot","cybersecurity",
        "networking","embedded systems","mobile development","game development",
        "product management","business analysis","digital marketing","seo"
    ],
}

ALL_SKILLS = {s for skills in SKILL_TAXONOMY.values() for s in skills}

# ── job role profiles ─────────────────────────────────────────────────────────
JOB_ROLES = {
    "Software Engineer": {
        "skills": ["python","java","javascript","git","rest api","sql","oop","system design","docker","unit testing"],
        "domain": "Engineering"
    },
    "Data Scientist": {
        "skills": ["python","machine learning","deep learning","pandas","numpy","scikit-learn","sql","statistics","tensorflow","data analysis"],
        "domain": "Data & AI"
    },
    "ML Engineer": {
        "skills": ["python","tensorflow","pytorch","docker","kubernetes","mlops","scikit-learn","aws","rest api","feature engineering"],
        "domain": "Data & AI"
    },
    "Frontend Developer": {
        "skills": ["javascript","typescript","react","vue","angular","css","html","git","rest api","unit testing"],
        "domain": "Engineering"
    },
    "Backend Developer": {
        "skills": ["python","java","node.js","sql","postgresql","redis","docker","rest api","microservices","git"],
        "domain": "Engineering"
    },
    "DevOps Engineer": {
        "skills": ["docker","kubernetes","aws","terraform","ci/cd","linux","bash","jenkins","prometheus","git"],
        "domain": "Infrastructure"
    },
    "Full Stack Developer": {
        "skills": ["javascript","react","node.js","python","sql","git","rest api","docker","mongodb","html"],
        "domain": "Engineering"
    },
    "Data Analyst": {
        "skills": ["sql","python","pandas","excel","data analysis","statistics","matplotlib","tableau","postgresql","r"],
        "domain": "Data & AI"
    },
    "Product Manager": {
        "skills": ["agile","scrum","jira","product management","communication","leadership","data analysis","project management","presentation","business analysis"],
        "domain": "Management"
    },
    "Business Analyst": {
        "skills": ["sql","excel","business analysis","jira","agile","data analysis","communication","presentation","project management","statistics"],
        "domain": "Business"
    },
    "Cloud Architect": {
        "skills": ["aws","azure","gcp","kubernetes","terraform","docker","microservices","system design","networking","ci/cd"],
        "domain": "Infrastructure"
    },
    "NLP / AI Engineer": {
        "skills": ["python","nlp","natural language processing","transformers","huggingface","pytorch","tensorflow","machine learning","rest api","docker"],
        "domain": "Data & AI"
    },
}

# ── helpers ───────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def extract_text(filepath):
    ext = filepath.rsplit(".", 1)[-1].lower()
    if ext == "txt":
        with open(filepath, encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == "pdf" and PDF_OK:
        text = []
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text.append(t)
        return "\n".join(text)
    if ext == "docx" and DOCX_OK:
        doc = DocxDocument(filepath)
        return "\n".join(p.text for p in doc.paragraphs)
    return ""

def preprocess(text):
    text = text.lower()
    if NLTK_OK:
        try:
            tokens = word_tokenize(text)
            stop = set(stopwords.words("english"))
            lem = WordNetLemmatizer()
            tokens = [lem.lemmatize(t) for t in tokens if t not in stop and t not in string.punctuation]
            return tokens, " ".join(tokens)
        except Exception:
            pass
    tokens = re.findall(r'\b[a-z][a-z0-9+#.]*\b', text)
    return tokens, " ".join(tokens)

def extract_skills(text):
    text_lower = text.lower()
    found = []
    for skill in ALL_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found.append(skill)
    return found

def tfidf_score(resume_text, jd_text):
    def tokenize(t):
        return re.findall(r'\b[a-z][a-z0-9+#.]*\b', t.lower())

    resume_tokens = tokenize(resume_text)
    jd_tokens     = tokenize(jd_text)
    vocab         = set(resume_tokens) | set(jd_tokens)
    if not vocab:
        return 0.0

    def tf(tokens):
        c = Counter(tokens)
        total = len(tokens) or 1
        return {w: c[w]/total for w in vocab}

    r_tf = tf(resume_tokens)
    j_tf = tf(jd_tokens)

    dot = sum(r_tf[w] * j_tf[w] for w in vocab)
    mag_r = math.sqrt(sum(v**2 for v in r_tf.values()))
    mag_j = math.sqrt(sum(v**2 for v in j_tf.values()))
    if mag_r == 0 or mag_j == 0:
        return 0.0
    return dot / (mag_r * mag_j)

def compute_match_score(resume_skills, jd_skills, resume_text, jd_text):
    if not jd_skills:
        cos = tfidf_score(resume_text, jd_text)
        return round(cos * 100, 1)
    matched = set(resume_skills) & set(jd_skills)
    skill_score = len(matched) / len(jd_skills) if jd_skills else 0
    cos = tfidf_score(resume_text, jd_text)
    return round((skill_score * 0.6 + cos * 0.4) * 100, 1)

def compute_ats_score(resume_text):
    """Dynamic ATS score across 7 independent signals. Max = 100."""
    text  = resume_text.lower()
    lines = resume_text.splitlines()
    score = 0
    breakdown = {}

    # 1. Contact info (max 15)
    contact = 0
    if re.search(r'[\w.+-]+@[\w-]+\.[a-z]{2,}', text):
        contact += 5
    if re.search(r'(\+?\d[\d\s\-]{8,}\d)', text):
        contact += 5
    if re.search(r'linkedin\.com/in/', text):
        contact += 5
    score += contact
    breakdown["Contact Info"] = {"score": contact, "max": 15}

    # 2. Resume sections (max 20)
    sections = 0
    section_kws = {
        "experience":  ["experience","work history","employment"],
        "education":   ["education","academic","qualification"],
        "skills":      ["skills","technical skills","competencies"],
        "projects":    ["projects","portfolio","works"],
        "summary":     ["summary","objective","profile","about"],
    }
    for kw_list in section_kws.values():
        if any(re.search(r'\b' + kw + r'\b', text) for kw in kw_list):
            sections += 4
    score += sections
    breakdown["Resume Sections"] = {"score": sections, "max": 20}

    # 3. Skill density (max 25)
    found_skills = extract_skills(resume_text)
    n = len(found_skills)
    if n >= 20:    skill_pts = 25
    elif n >= 15:  skill_pts = 20
    elif n >= 10:  skill_pts = 15
    elif n >= 5:   skill_pts = 10
    elif n >= 3:   skill_pts = 5
    else:          skill_pts = 0
    score += skill_pts
    breakdown["Skill Density"] = {"score": skill_pts, "max": 25}

    # 4. Experience years (max 15)
    years_found = re.findall(r'(\d+)\+?\s*(?:years?|yrs?)', text)
    total_yrs = max((int(y) for y in years_found), default=0)
    if total_yrs >= 7:   exp_pts = 15
    elif total_yrs >= 5: exp_pts = 12
    elif total_yrs >= 3: exp_pts = 9
    elif total_yrs >= 1: exp_pts = 5
    else:                exp_pts = 0
    score += exp_pts
    breakdown["Experience Years"] = {"score": exp_pts, "max": 15}

    # 5. Word count (max 10)
    word_count = len(resume_text.split())
    if word_count >= 500:   wc_pts = 10
    elif word_count >= 300: wc_pts = 7
    elif word_count >= 150: wc_pts = 4
    elif word_count >= 50:  wc_pts = 1
    else:                   wc_pts = 0
    score += wc_pts
    breakdown["Word Count"] = {"score": wc_pts, "max": 10}

    # 6. Bullet points (max 10)
    bullet_lines = sum(1 for l in lines if re.match(r'^\s*[•\-\*\>✓✔▪◦]\s', l))
    if bullet_lines >= 10:  bp_pts = 10
    elif bullet_lines >= 5: bp_pts = 7
    elif bullet_lines >= 2: bp_pts = 4
    elif bullet_lines >= 1: bp_pts = 2
    else:                   bp_pts = 0
    score += bp_pts
    breakdown["Bullet Points"] = {"score": bp_pts, "max": 10}

    # 7. Quantified achievements (max 5)
    quant = re.findall(r'\b\d+[\%xX]\b|\$\s*\d+|\b\d{2,}\s*(users|clients|projects|employees|customers)\b', text)
    quant_pts = min(5, len(quant) * 2)
    score += quant_pts
    breakdown["Quantified Metrics"] = {"score": quant_pts, "max": 5}

    return min(score, 100), breakdown

def match_all_roles(resume_skills, resume_text):
    results = []
    for role, data in JOB_ROLES.items():
        role_skills = data["skills"]
        matched = set(resume_skills) & set(role_skills)
        cos = tfidf_score(resume_text, " ".join(role_skills))
        skill_ratio = len(matched) / len(role_skills) if role_skills else 0
        final = round((skill_ratio * 0.6 + cos * 0.4) * 100, 1)
        results.append({
            "role": role,
            "score": final,
            "matched": len(matched),
            "total": len(role_skills),
            "domain": data["domain"],
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:5]

def generate_insights(resume_skills, jd_skills, ats_score, match_score):
    matched  = set(resume_skills) & set(jd_skills) if jd_skills else set()
    missing  = set(jd_skills) - set(resume_skills) if jd_skills else set()
    insights = []

    if match_score >= 75:
        insights.append({"type": "strength", "text": f"Strong alignment with the job description — {match_score}% match score."})
    elif match_score >= 50:
        insights.append({"type": "info", "text": f"Moderate match ({match_score}%). Highlight {', '.join(list(matched)[:3])} more prominently."})
    else:
        insights.append({"type": "warning", "text": f"Low match ({match_score}%). Tailor your resume specifically to this role."})

    if missing:
        insights.append({"type": "gap", "text": f"Missing key skills: {', '.join(list(missing)[:5])}. Consider adding them if applicable."})

    if ats_score >= 70:
        insights.append({"type": "strength", "text": f"ATS score {ats_score}% — your resume is well-structured for automated screening."})
    elif ats_score >= 40:
        insights.append({"type": "info", "text": f"ATS score {ats_score}% — add contact details, more sections, and bullet points to improve."})
    else:
        insights.append({"type": "warning", "text": f"ATS score {ats_score}% — your resume may be filtered out. Add email, phone, and section headers."})

    if len(resume_skills) >= 10:
        insights.append({"type": "strength", "text": f"{len(resume_skills)} skills detected — great breadth of technical keywords."})
    else:
        insights.append({"type": "gap", "text": f"Only {len(resume_skills)} skills found. Expand your skills section with specific tools and technologies."})

    insights.append({"type": "info", "text": "Use quantified achievements (e.g., 'improved performance by 40%') to stand out to ATS and recruiters."})
    return insights

# ── routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        resume_text = ""

        # ── get resume text ───────────────────────────────────────────────
        if "resume_file" in request.files:
            f = request.files["resume_file"]
            if f and f.filename and allowed_file(f.filename):
                fname = secure_filename(f.filename)
                path  = os.path.join(app.config["UPLOAD_FOLDER"], fname)
                f.save(path)
                try:
                    resume_text = extract_text(path)
                finally:
                    if os.path.exists(path):
                        os.remove(path)

        if not resume_text:
            resume_text = request.form.get("resume_text", "").strip()

        jd_text = request.form.get("jd_text", "").strip()

        if not resume_text:
            return jsonify({"error": "No resume content provided."}), 400

        # ── analyse ────────────────────────────────────────────────────────
        resume_skills = extract_skills(resume_text)
        jd_skills     = extract_skills(jd_text) if jd_text else []

        match_score          = compute_match_score(resume_skills, jd_skills, resume_text, jd_text)
        ats_score, ats_break = compute_ats_score(resume_text)
        top_roles            = match_all_roles(resume_skills, resume_text)
        insights             = generate_insights(resume_skills, jd_skills, ats_score, match_score)

        matched  = sorted(set(resume_skills) & set(jd_skills)) if jd_skills else []
        missing  = sorted(set(jd_skills) - set(resume_skills)) if jd_skills else []

        # categorise extracted skills
        categorised = {}
        for cat, skills in SKILL_TAXONOMY.items():
            found = [s for s in skills if s in resume_skills]
            if found:
                categorised[cat] = found

        return jsonify({
            "match_score":     match_score,
            "ats_score":       ats_score,
            "ats_breakdown":   ats_break,
            "resume_skills":   resume_skills,
            "jd_skills":       jd_skills,
            "matched_skills":  matched,
            "missing_skills":  missing,
            "categorised_skills": categorised,
            "top_roles":       top_roles,
            "insights":        insights,
            "resume_word_count": len(resume_text.split()),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500

# ── run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
