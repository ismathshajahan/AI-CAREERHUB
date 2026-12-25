from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Small educational dataset. Add more careers and skills for a larger project.
CAREERS = [
    {
        "title": "Full Stack Developer",
        "description": "Build frontend websites and backend APIs using HTML CSS JavaScript React Node SQL databases testing Git.",
        "required_skills": ["HTML", "CSS", "JavaScript", "React", "Node.js", "SQL", "Git"],
        "resources": ["MDN Web Docs", "React official tutorial", "Node.js Learn"]
    },
    {
        "title": "Data Analyst",
        "description": "Analyse data using Python SQL Excel statistics dashboards visualisation communication and problem solving.",
        "required_skills": ["Python", "SQL", "Excel", "Statistics", "Data Visualization"],
        "resources": ["Kaggle Learn", "Microsoft Learn: Power BI", "Python pandas documentation"]
    },
    {
        "title": "AI / Machine Learning Engineer",
        "description": "Develop intelligent systems using Python machine learning scikit-learn pandas numpy statistics algorithms deep learning.",
        "required_skills": ["Python", "Machine Learning", "scikit-learn", "Pandas", "NumPy", "Statistics"],
        "resources": ["Google Machine Learning Crash Course", "scikit-learn tutorials", "Kaggle Learn"]
    },
    {
        "title": "Cybersecurity Analyst",
        "description": "Protect networks systems and applications using networking Linux security monitoring risk analysis ethical hacking.",
        "required_skills": ["Networking", "Linux", "Cybersecurity", "Python", "Security Fundamentals"],
        "resources": ["Cisco Networking Academy", "TryHackMe beginner paths", "Linux Journey"]
    },
    {
        "title": "UI/UX Designer",
        "description": "Design user experiences with research wireframes prototyping Figma creativity communication and usability testing.",
        "required_skills": ["Figma", "Wireframing", "User Research", "Prototyping", "Visual Design"],
        "resources": ["Figma Learn", "Google UX Design resources", "Nielsen Norman Group articles"]
    },
    {
        "title": "Cloud Engineer",
        "description": "Deploy and maintain cloud infrastructure using Linux networking AWS Azure Docker automation and security.",
        "required_skills": ["Linux", "Networking", "AWS", "Azure", "Docker", "Scripting"],
        "resources": ["AWS Skill Builder", "Microsoft Learn Azure", "Docker getting started"]
    }
]

def clean_list(value):
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]

@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "AI CareerHub recommendation engine"})

@app.post("/recommend")
def recommend():
    data = request.get_json(silent=True) or {}
    skills = clean_list(data.get("skills"))
    interests = clean_list(data.get("interests"))
    education = str(data.get("education", "")).strip()
    experience = str(data.get("experienceLevel", "Beginner")).strip()

    if not skills and not interests:
        return jsonify({"message": "Please provide at least one skill or interest."}), 400

    user_text = " ".join(skills + interests + [education, experience])
    career_texts = [career["description"] for career in CAREERS]

    # TF-IDF converts text into numbers. Cosine similarity compares those vectors.
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([user_text] + career_texts)
    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    results = []
    user_skills_lower = {skill.lower() for skill in skills}
    for career, score in zip(CAREERS, scores):
        matched = [
            skill for skill in career["required_skills"]
            if skill.lower() in user_skills_lower
        ]
        missing = [
            skill for skill in career["required_skills"]
            if skill.lower() not in user_skills_lower
        ]
        results.append({
            "title": career["title"],
            "matchScore": round(float(score) * 100, 1),
            "matchedSkills": matched,
            "missingSkills": missing,
            "resources": career["resources"]
        })

    results.sort(key=lambda item: item["matchScore"], reverse=True)
    return jsonify({
        "method": "TF-IDF + cosine similarity",
        "notice": "Scores indicate text similarity for educational guidance, not guaranteed job suitability.",
        "recommendations": results
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
