# ============================================================
#  DecodeLabs – AI Internship | Project 3
#  AI Recommendation Logic  🤖
#  Author : Fakhir Ali Khan
#  Algorithm : Content-Based Filtering
#             (TF-IDF Vectorization + Cosine Similarity)
#  Dataset  : raw_skills.csv (20 job roles, tech skill tags)
#  Pipeline : IPO Model → Input → Process → Output
#  Logic    : 4-Step Ranking Pipeline
#             Step 1: Ingestion  → Capture user skills
#             Step 2: Scoring    → Cosine Similarity per role
#             Step 3: Sorting    → Rank by score descending
#             Step 4: Filtering  → Return Top-N results only
# ============================================================

# ── IMPORTS ──────────────────────────────────────────────────
import os
import pandas as pd                                  # Dataset handling
import numpy as np                                   # Numerical operations
from sklearn.feature_extraction.text import TfidfVectorizer  # TF-IDF Engine
from sklearn.metrics.pairwise import cosine_similarity        # Similarity Math


# ════════════════════════════════════════════════════════════
#  PHASE 1 — INPUT
#  Load the dataset and prepare the knowledge base
# ════════════════════════════════════════════════════════════

# Load our job roles dataset (the "items" in our recommendation engine)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE_DIR, 'raw_skills.csv'))

print("=" * 62)
print("  🎯  DecodeLabs Project 3 — Tech Stack Recommender  🎯")
print("=" * 62)

print("\n📂 KNOWLEDGE BASE LOADED")
print(f"  Total Job Roles : {len(df)}")
print(f"  Columns         : {list(df.columns)}")
print("\n  Available Career Paths:")
for i, role in enumerate(df['job_role'].tolist(), 1):
    print(f"    {i:2}. {role}")


# ════════════════════════════════════════════════════════════
#  PHASE 2 — PROCESS (Part A): TF-IDF VECTORIZATION
#
#  WHY TF-IDF?
#  Machines don't understand words like "Python" or "Docker".
#  They understand NUMBERS.
#
#  TF-IDF converts skill tags into weighted numerical vectors.
#  - TF  (Term Frequency)  → How often a skill appears in a role
#  - IDF (Inverse Doc Freq)→ Penalizes generic skills (like "python"
#        which appears in many roles) and rewards specific ones
#        (like "solidity" which only appears in Blockchain roles)
#
#  Result: Specific & unique skills carry MORE weight.
#          Generic skills carry LESS weight.
#  This is far superior to simple 0/1 binary matching.
# ════════════════════════════════════════════════════════════

# Build the TF-IDF engine on our job roles dataset
tfidf = TfidfVectorizer()

# Fit and transform: converts all skill strings → weighted vectors
# Each job role becomes a vector in a shared mathematical space
role_matrix = tfidf.fit_transform(df['skills'])

print("\n⚙️  TF-IDF VECTORIZATION")
print(f"  Vocabulary Size  : {len(tfidf.vocabulary_)} unique skill terms")
print(f"  Matrix Shape     : {role_matrix.shape}  → (roles × skill_terms)")
print(f"  Method           : TF × IDF weighting (specific > generic)")


# ════════════════════════════════════════════════════════════
#  PHASE 2 — PROCESS (Part B): USER INPUT INGESTION
#
#  STEP 1 OF PIPELINE: INGESTION
#  The user provides minimum 3 skills.
#  These are joined into a single string (same format as dataset)
#  and transformed using the SAME TF-IDF vocabulary.
#
#  CRITICAL RULE: We use tfidf.transform() NOT fit_transform()
#  because the vocabulary must stay the same as our dataset.
#  If a user types a skill not in our vocab, it gets ignored
#  gracefully (no crash).
# ════════════════════════════════════════════════════════════

# ── USER PROFILE (Simulating 3 different user inputs) ────────

user_profiles = [
    {
        "name"   : "User A — The Data Person",
        "skills" : ["python", "machine_learning", "sql", "statistics"]
    },
    {
        "name"   : "User B — The Cloud/DevOps Person",
        "skills" : ["docker", "kubernetes", "aws", "automation", "linux"]
    },
    {
        "name"   : "User C — The Web Developer",
        "skills" : ["javascript", "react", "html", "css", "node_js"]
    }
]


# ════════════════════════════════════════════════════════════
#  CORE FUNCTION: The Recommendation Engine
#  This is the heart of the system — the Digital Matchmaker
# ════════════════════════════════════════════════════════════

def recommend(user_skills, top_n=3):
    """
    Content-Based Tech Stack Recommender.

    Pipeline:
      Step 1 - Ingestion  : Convert user skills list → TF-IDF vector
      Step 2 - Scoring    : Calculate Cosine Similarity vs all roles
      Step 3 - Sorting    : Sort by score descending
      Step 4 - Filtering  : Return only Top-N results

    Args:
        user_skills (list): Minimum 3 skills from the user
        top_n       (int) : Number of recommendations to return

    Returns:
        list of tuples: [(rank, job_role, score, matched_skills), ...]
    """

    # ── COLD START GUARD ─────────────────────────────────────
    # As taught in the slides — if user provides no skills,
    # cosine similarity = 0 for all roles (zero vector problem).
    # We handle this gracefully.
    if len(user_skills) < 3:
        print("  ⚠️  Cold Start Warning: Please provide at least 3 skills.")
        print("  💡  Falling back to Global Popularity (Top Trending Roles)...")
        return None

    # ── STEP 1: INGESTION ────────────────────────────────────
    # Join user skills into a single string → same format as dataset
    user_string = ' '.join([skill.lower().replace(' ', '_')
                             for skill in user_skills])

    # Transform using SAME vocabulary (no re-fitting!)
    user_vector = tfidf.transform([user_string])

    # ── STEP 2: SCORING (Cosine Similarity) ──────────────────
    # Cosine similarity measures the ANGLE between two vectors.
    # It ignores magnitude — only direction (orientation) matters.
    # Score 1.0 = perfectly aligned | Score 0.0 = no overlap
    #
    # Formula: cos(θ) = (A · B) / (||A|| × ||B||)
    scores = cosine_similarity(user_vector, role_matrix).flatten()

    # ── STEP 3: SORTING ──────────────────────────────────────
    # argsort gives indices sorted ascending → [::-1] reverses to descending
    sorted_indices = scores.argsort()[::-1]

    # ── STEP 4: FILTERING (Top-N) ────────────────────────────
    # Truncate to Top-N to prevent "Choice Overload"
    results = []
    user_skill_set = set(s.lower().replace(' ', '_') for s in user_skills)

    for rank, idx in enumerate(sorted_indices[:top_n], 1):
        role       = df.iloc[idx]['job_role']
        score      = scores[idx]
        role_skills = set(df.iloc[idx]['skills'].split())
        matched    = user_skill_set.intersection(role_skills)
        results.append((rank, role, score, matched))

    return results


# ════════════════════════════════════════════════════════════
#  PHASE 3 — OUTPUT: DISPLAY RECOMMENDATIONS
# ════════════════════════════════════════════════════════════

def display_results(user_name, user_skills, results):
    """Display the Top-N recommendations in a clean format."""

    print(f"\n{'─' * 62}")
    print(f"  👤  {user_name}")
    print(f"  🔧  Input Skills : {user_skills}")
    print(f"{'─' * 62}")

    if results is None:
        # Cold Start fallback — show trending roles
        print("\n  📈 TRENDING / POPULAR ROLES (Fallback):")
        trending = ["Data Scientist", "Full Stack Developer", "DevOps Engineer"]
        for i, role in enumerate(trending, 1):
            print(f"     {i}. {role}")
        return

    print(f"\n  🏆  TOP {len(results)} RECOMMENDED CAREER PATHS:\n")
    for rank, role, score, matched in results:
        bar_length = int(score * 30)
        bar = "█" * bar_length + "░" * (30 - bar_length)
        print(f"  #{rank}  {role}")
        print(f"       Match Score  : {score:.4f}  ({score*100:.1f}% alignment)")
        print(f"       Visual       : [{bar}]")
        print(f"       Matched Tags : {sorted(matched) if matched else 'Weighted similarity'}")
        print()


# ── RUN ALL USER PROFILES ────────────────────────────────────

print("\n" + "=" * 62)
print("  📈  OUTPUT — PERSONALIZED RECOMMENDATIONS")
print("=" * 62)

for profile in user_profiles:
    results = recommend(profile['skills'], top_n=3)
    display_results(profile['name'], profile['skills'], results)


# ════════════════════════════════════════════════════════════
#  BONUS — LIVE INTERACTIVE DEMO
#  Fakhir's own skill profile
# ════════════════════════════════════════════════════════════

print("=" * 62)
print("  🌟  LIVE DEMO — Fakhir's Skill Profile")
print("=" * 62)

fakhir_skills = ["python", "matlab", "ros", "control_systems",
                 "machine_learning", "automation", "sensors"]

results = recommend(fakhir_skills, top_n=3)
display_results("Fakhir Ali Khan — Mechatronics + AI", fakhir_skills, results)


# ── COLD START DEMO ──────────────────────────────────────────
print("=" * 62)
print("  🧊  COLD START DEMO — Only 1 skill provided")
print("=" * 62)
results = recommend(["python"], top_n=3)
display_results("New User (Cold Start)", ["python"], results)


print("\n" + "=" * 62)
print("  ✅  Project 3 Complete! Recommendation Engine Deployed.")
print("=" * 62)
