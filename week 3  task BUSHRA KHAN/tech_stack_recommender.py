"""
=====================================================================
 PROJECT 3 : AI RECOMMENDATION LOGIC — TECH STACK RECOMMENDER
 DecodeLabs Industrial Training Program | Batch 2026
=====================================================================

Goal (Roman Urdu):
Ye script ek "Content-Based Filtering" recommendation engine hai jo
user ke diye gaye skills (kam az kam 3) ko dekh kar top-3 sab se
relevant Job Roles (career paths) suggest karta hai.

Architecture: INPUT -> PROCESS -> OUTPUT (IPO Model)
    INPUT   : User ke skills (jaise Python, Cloud, Automation)
    PROCESS : TF-IDF Vectorization + Cosine Similarity
    OUTPUT  : Top-N (Top 3) ranked Job Roles

Pipeline (4 Steps):
    1. Ingestion  -> User input capture karna
    2. Scoring    -> Har job role ke against Cosine Similarity nikalna
    3. Sorting    -> Scores ko descending order me sort karna
    4. Filtering  -> Sirf Top-3 matches ko final output me dikhana

Why Content-Based Filtering (not Collaborative)?
    Collaborative filtering ko bohot saara historical user data
    chahiye hota hai ("users who liked X also liked Y"). Hamare paas
    wo data nahi hai, is liye hum seedha ITEM ATTRIBUTES (job role
    skills) ko USER PROFILE (user skills) se compare karte hain —
    isko "Content-Based Filtering" kehte hain.

Why TF-IDF instead of simple binary (1/0) overlap?
    Simple overlap (Jaccard) generic aur specific skills ko barabar
    weight deta hai. TF-IDF un skills ko zyada importance deta hai
    jo dataset me kam frequent (unique/specific) hain, aur un
    skills ko kam weight deta hai jo har jagah repeat ho rahi hain
    (generic). Isse matching zyada meaningful ban jati hai.

Why Cosine Similarity instead of Euclidean Distance?
    Euclidean distance vector ki "length/magnitude" se affect hoti
    hai — agar ek job role ki skill-list lambi ho to distance
    galat tareeqe se badh jati hai. Cosine Similarity sirf vectors
    ke "angle" (orientation) ko dekhti hai, is liye ye magnitude se
    independent hoti hai aur industry-standard approach hai.
=====================================================================
"""

import sys
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------
DATA_FILE = Path(__file__).parent / "raw_skills.csv"
MIN_USER_INPUTS = 3      # Requirement: minimum 3 user inputs (Ingestion step)
TOP_N = 3                # Output: Top-3 recommended job roles


# ---------------------------------------------------------------
# STEP 0 : DATA LOADING (prepares the "Item" side of the engine)
# ---------------------------------------------------------------
def load_dataset(path: Path):
    """
    raw_skills.csv se job roles aur unki skills load karta hai.
    Har row ek "Item" (job role) hai jiska "content" uski skills
    ki string hai — yehi TF-IDF ke liye document ban'ta hai.
    """
    if not path.exists():
        sys.exit(f"[ERROR] Dataset not found at: {path}")

    job_roles, skill_documents = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            job_roles.append(row["job_role"].strip())
            skill_documents.append(row["skills"].strip())

    if not job_roles:
        sys.exit("[ERROR] Dataset is empty. Please add job roles and skills.")

    return job_roles, skill_documents


# ---------------------------------------------------------------
# STEP 1 : INGESTION (capture user state)
# ---------------------------------------------------------------
def get_user_skills_interactive():
    """
    User se interactively kam az kam 3 skills leta hai.
    Ye "Ingestion" step hai jo raw user state ko capture karta hai.
    """
    print("=" * 60)
    print(" TECH STACK RECOMMENDER — DecodeLabs Project 3")
    print("=" * 60)
    print(f"Please enter at least {MIN_USER_INPUTS} of your skills.")
    print("(Type one skill per line. Press Enter on a blank line to finish.)\n")

    skills = []
    while True:
        skill = input(f"Skill #{len(skills) + 1}: ").strip()
        if skill == "":
            if len(skills) >= MIN_USER_INPUTS:
                break
            print(f"  -> You must enter at least {MIN_USER_INPUTS} skills before finishing.")
            continue
        skills.append(skill)

    return skills


def validate_user_skills(skills):
    """
    Guideline ke mutabiq: 'Standard: All projects must be verified
    for quality.' — is liye hum yahan input ko validate karte hain
    ke minimum requirement poori ho rahi hai.
    """
    if len(skills) < MIN_USER_INPUTS:
        raise ValueError(
            f"At least {MIN_USER_INPUTS} skills are required. "
            f"Received only {len(skills)}."
        )
    return [s.strip() for s in skills if s.strip()]


# ---------------------------------------------------------------
# STEP 2 : SCORING (Vector Mapping + TF-IDF + Cosine Similarity)
# ---------------------------------------------------------------
def build_similarity_scores(job_roles, skill_documents, user_skills):
    """
    Ye function poore 'Process' phase ko implement karta hai:

    1. Vector Mapping: User skills aur job-role skills, dono ko
       ek hi "shared vocabulary space" me numerical vectors
       (TF-IDF) me convert karte hain.
    2. Scoring: User profile vector ko har job-role vector ke
       against Cosine Similarity se compare karte hain.

    Important: Item aur User dono ka vocabulary same hona chahiye,
    is liye hum vectorizer ko sirf dataset (item corpus) par fit
    karte hain aur phir user input ko usi vectorizer se transform
    karte hain (fit vs transform ka farq yahi hai).
    """
    # User ke skills ko ek single "document" (string) me convert karna
    user_document = " ".join(user_skills)

    # TF-IDF Vectorizer: item corpus par "fit" karte hain taake
    # vocabulary sirf dataset ke known skills tak mehdood rahe
    vectorizer = TfidfVectorizer(token_pattern=r"[A-Za-z0-9\+\#\.\-]+")
    item_matrix = vectorizer.fit_transform(skill_documents)   # (n_items, n_features)
    user_vector = vectorizer.transform([user_document])       # (1, n_features)

    # Cosine Similarity: user_vector ko har item_vector se compare karna
    similarity_scores = cosine_similarity(user_vector, item_matrix).flatten()

    return list(zip(job_roles, similarity_scores))


# ---------------------------------------------------------------
# STEP 3 & 4 : SORTING + FILTERING (Ranking Pipeline)
# ---------------------------------------------------------------
def rank_and_filter(scored_roles, top_n=TOP_N):
    """
    Step 3 (Sorting): Scores ko descending order me sort karna.
    Step 4 (Filtering): Sirf Top-N results ko rakhna (choice
    overload se bachne ke liye).
    """
    ranked = sorted(scored_roles, key=lambda pair: pair[1], reverse=True)
    return ranked[:top_n]


# ---------------------------------------------------------------
# COLD START HANDLING
# ---------------------------------------------------------------
def handle_cold_start(top_matches, job_roles):
    """
    'The Achilles Heel: The Cold Start Problem' — Agar user ki
    skills dataset ki kisi bhi vocabulary se match hi nahi karti,
    to saare scores 0 aa jate hain (zero vector). Is halat me hum
    "Trending Fallback" use karte hain: dataset ke pehle N roles
    ko generic/popular suggestion ke tor par dikhate hain, saath
    hi user ko clearly bata dete hain ke ye exact match nahi hai.
    """
    if all(score == 0 for _, score in top_matches):
        print("\n[NOTICE] No direct skill overlap found in the dataset "
              "(Cold Start scenario detected).")
        print("Showing trending / popular roles as a fallback instead:\n")
        fallback = [(role, 0.0) for role in job_roles[:TOP_N]]
        return fallback, True
    return top_matches, False


# ---------------------------------------------------------------
# STEP 5 : OUTPUT DISPLAY
# ---------------------------------------------------------------
def display_results(results, is_fallback=False):
    print("\n" + "=" * 60)
    header = "TRENDING JOB ROLES (Fallback)" if is_fallback else "TOP 3 RECOMMENDED JOB ROLES"
    print(f" {header}")
    print("=" * 60)
    for rank, (role, score) in enumerate(results, start=1):
        if is_fallback:
            print(f"{rank}. {role}")
        else:
            match_percent = round(score * 100, 2)
            print(f"{rank}. {role:<28} | Match Score: {match_percent}%")
    print("=" * 60)


# ---------------------------------------------------------------
# MAIN PIPELINE (orchestrates the full IPO model)
# ---------------------------------------------------------------
def recommend_tech_stack(user_skills, dataset_path=DATA_FILE):
    """
    Poori pipeline ko ek jagah run karta hai. Ye function directly
    bhi call ho sakta hai (e.g. testing / other scripts / imports)
    bina interactive input ke.
    """
    user_skills = validate_user_skills(user_skills)
    job_roles, skill_documents = load_dataset(dataset_path)

    scored_roles = build_similarity_scores(job_roles, skill_documents, user_skills)
    top_matches = rank_and_filter(scored_roles, top_n=TOP_N)
    top_matches, is_fallback = handle_cold_start(top_matches, job_roles)

    return top_matches, is_fallback


def main():
    user_skills = get_user_skills_interactive()

    try:
        results, is_fallback = recommend_tech_stack(user_skills)
    except ValueError as e:
        sys.exit(f"[ERROR] {e}")

    print(f"\nYour input skills: {', '.join(user_skills)}")
    display_results(results, is_fallback)


if __name__ == "__main__":
    main()
