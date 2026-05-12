import math
from collections import defaultdict

resumes = [
    {"id": "01", "name": "Arjun Sharma", "skills": "Pyhton, Machine Learning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair", "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta", "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": "04", "name": "Sneha Patel", "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh", "skills": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta", "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao", "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar", "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera lyer", "skills": "python, R, statistics, ML, regression, clustering, Power-Bl"}
]

jds = [
    {"id": "JD-1", "company": "Kakao", "role": "ML Engineer", "skills": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics"},
    {"id": "JD-2", "company": "Naver", "role": "Backend Engineer", "skills": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis"},
    {"id": "JD-3", "company": "Line", "role": "Frontend Engineer", "skills": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"}
]

SKILL_ALIASES = {
    "python": "python", "pyhton": "python", "java": "java", "javascript": "javascript", "javascrpit": "javascript",
    "js": "javascript", "typescript": "typescript", "typescrpit": "typescript", "c++": "cpp", "cpp": "cpp",
    "r": "", "kotlin": "kotlin", "machinelearning": "machine learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning", "deeplearning": "deep_learning",
    "deep learning": "deep_learning", "deep-learning": "deep_learning", "tensorflow": "tensorflow",
    "pytorch": "pytorch", "keras": "keras", "nip": "nlp", "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering", "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering", "data-viz": "data_visualization",
    "data visualization": "data_visualization", "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization", "power bi": "data_visualization",
    "powerbi": "data_visualization", "pandas": "pandas", "numpy": "numpy", "react": "react", "reacts": "react",
    "reactjs": "react", "vue": "vue", "vue.js": "vue", "vuejs": "vue", "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css", "html": "html_css", "css": "html_css", "jest": "jest",
    "graphql": "graphql", "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs", "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot", "rest api": "rest_api", "rest": "rest_api",
    "restapi": "rest_api", "microservices": "microservices", "sql": "sql", "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql", "mongodb": "mongodb", "redis": "redis",
    "docker": "docker", "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci ca": "ci_cd", "aws": "aws", "android": "android",
    "firebase": "firebase", "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming", "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma"
}

def normalize_and_deduplicate(skill_string):
    tokens = [s.strip().lower() for s in skill_string.split(',')]
    normalized = set()
    for token in tokens:
        if token in SKILL_ALIASES:
            mapped = SKILL_ALIASES[token]
            if mapped:
                normalized.add(mapped)
    return list(normalized)

for r in resumes:
    r['norm_skills'] = normalize_and_deduplicate(r['skills'])
for jd in jds:
    jd['norm_skills'] = normalize_and_deduplicate(jd['skills'])

vocab_set = set()
for r in resumes:
    vocab_set.update(r['norm_skills'])
vocab = sorted(list(vocab_set))

df = defaultdict(int)
for skill in vocab:
    for r in resumes:
        if skill in r['norm_skills']:
            df[skill] += 1

idf = {}
for skill in vocab:
    idf[skill] = math.log(10 / df[skill]) if df[skill] > 0 else 0

for r in resumes:
    N = len(r['norm_skills'])
    r['tfidf_vec'] = []
    for skill in vocab:
        if skill in r['norm_skills']:
            r['tfidf_vec'].append((1 / N) * idf[skill])
        else:
            r['tfidf_vec'].append(0.0)

for jd in jds:
    jd['bin_vec'] = []
    for skill in vocab:
        if skill in jd['norm_skills']:
            jd['bin_vec'].append(1.0)
        else:
            jd['bin_vec'].append(0.0)

def cosine_similarity(vec_a, vec_b):
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

for jd in jds:
    results = []
    for r in resumes:
        sim = cosine_similarity(r['tfidf_vec'], jd['bin_vec'])
        results.append((r['name'], sim))
    
    results.sort(key=lambda x: (-x[1], x[0]))
    top_3 = results[:3]
    
    formatted_top_3 = ", ".join([f"{name} ({score:.2f})" for name, score in top_3])
    print(f"{jd['id']}")
    print(f"{jd['company']} ({jd['role']})")
    print(formatted_top_3)
    if jd != jds[-1]:
        print()
