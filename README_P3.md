# 🎯 DecodeLabs AI Internship — Project 3
## AI Recommendation Logic: Tech Stack Recommender

**Author:** Fakhir Ali Khan  
**Batch:** 2026 | Powered by DecodeLabs  
**Algorithm:** Content-Based Filtering (TF-IDF + Cosine Similarity)

---

## 📋 Project Overview

A **Tech Stack Recommender** that maps a user's raw skills to the Top-3 most relevant career paths using Content-Based Filtering. This is the same logic used by Netflix and Amazon — but applied to career recommendations.

---

## 🏗️ Pipeline Architecture

```
INPUT               →    PROCESS                    →    OUTPUT
────────────────────────────────────────────────────────────────
User Skills (3+)         Step 1: Ingestion                Top-3
raw_skills.csv      →    Step 2: TF-IDF + Cosine Sim  →   Career
                         Step 3: Sorting (descending)     Paths
                         Step 4: Filtering (Top-N)
```

---

## 🧠 Key Concepts Applied

| Concept | What It Does |
|---------|-------------|
| **TF-IDF Vectorization** | Converts skill tags to weighted numerical vectors. Specific skills (e.g. `solidity`) carry more weight than generic ones (e.g. `python`) |
| **Cosine Similarity** | Measures the angle between two vectors — ignores magnitude, only cares about direction/orientation. Industry standard for recommendation engines |
| **Content-Based Filtering** | Matches user profile to item attributes (job role skills) without needing other users' data |
| **Cold Start Handling** | If user provides fewer than 3 skills, falls back to trending/popular roles |
| **Top-N Filtering** | Returns only the top 3 matches to prevent choice overload |

---

## 📊 Dataset: raw_skills.csv

20 job roles with associated skill tags, including:
Data Scientist, ML Engineer, DevOps Engineer, Full Stack Developer, Robotics Engineer, Blockchain Developer, and more.

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/decodelabs-ai-project3.git
cd decodelabs-ai-project3

# 2. Install dependencies
pip install scikit-learn numpy pandas

# 3. Run the recommender
python project3_recommender.py
```

---

## 🌺 Sample Output

```
👤  Fakhir Ali Khan — Mechatronics + AI
🔧  Input Skills : ['python', 'matlab', 'ros', 'control_systems', 'machine_learning']

🏆  TOP 3 RECOMMENDED CAREER PATHS:

#1  Robotics Engineer
    Match Score  : 0.7755  (77.6% alignment)
    Visual       : [███████████████████████░░░░░░░]
    Matched Tags : ['control_systems', 'matlab', 'python', 'ros']

#2  IoT Developer
    Match Score  : 0.2556  (25.6% alignment)

#3  Machine Learning Engineer
    Match Score  : 0.1797  (18.0% alignment)
```

---

## 📦 Requirements

```
scikit-learn
numpy
pandas
```

---

*DecodeLabs Industrial Training Kit — Batch 2026*
