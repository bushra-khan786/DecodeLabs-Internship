# Tech Stack Recommender — Project 3 (AI Recommendation Logic)

**DecodeLabs Industrial Training Program | Batch 2026**

A content-based filtering recommendation engine that maps a user's raw
skills to the most relevant career/job roles, using **TF-IDF
vectorization** and **Cosine Similarity** — the same core techniques
behind engines like Netflix's and Amazon's recommenders.

---

## 1. Goal

Given at least **3 user-provided skills**, the engine returns the
**Top-3 ranked job roles** that best match those skills, based on
angular similarity in a shared TF-IDF vector space.

## 2. Files

| File | Purpose |
|---|---|
| `raw_skills.csv` | Dataset — 20 job roles, each with a list of associated skills (the "items"). |
| `tech_stack_recommender.py` | Main script implementing the full IPO pipeline. |
| `README.md` | This file. |

## 3. Architecture — IPO Model

```
INPUT (User Skills) → PROCESS (TF-IDF + Cosine Similarity) → OUTPUT (Top-3 Job Roles)
```

### Why Content-Based Filtering?
Collaborative filtering needs large historical interaction data
("users who picked X also picked Y"). We don't have that here, so we
compare **item attributes** (job-role skills) directly against the
**user profile** (user's own skills) — this is Content-Based
Filtering, and it works from day one without a "cold start" on the
item side.

### Why TF-IDF instead of simple binary overlap (Jaccard)?
A simple 1/0 overlap count treats a generic skill (e.g. "SQL",
appearing in many roles) exactly the same as a rare, highly
descriptive skill (e.g. "Kubernetes"). **TF-IDF** downweights
high-frequency/generic terms and upweights rare/specific ones, so the
similarity score reflects real relevance, not just word count.

### Why Cosine Similarity instead of Euclidean Distance?
Euclidean distance is sensitive to vector **magnitude** — a job role
with a longer skill list would appear "farther away" even if it
shares the same proportion of relevant skills. **Cosine similarity**
only measures the **angle** between vectors, so it's invariant to
length and focuses purely on how well the *pattern* of skills aligns.
Score interpretation:

| Score | Meaning |
|---|---|
| 1 | Perfectly aligned (identical skill orientation) |
| 0 | No shared characteristics (orthogonal) |
| -1 | Not possible here (TF-IDF values are non-negative) |

## 4. The 4-Step Ranking Pipeline

1. **Ingestion** — Capture at least 3 user skills.
2. **Scoring** — Convert user input and every job role into TF-IDF
   vectors in the same vocabulary space, then compute Cosine
   Similarity between the user vector and every item vector.
3. **Sorting** — Sort all job roles by similarity score, descending.
4. **Filtering** — Truncate to the Top-3 highest-scoring roles to
   avoid choice overload.

## 5. Cold Start Handling

If a user enters skills that don't exist anywhere in the dataset
vocabulary (e.g. completely unrelated hobbies), every similarity
score becomes `0` — the classic **Cold Start problem**. In that case
the engine automatically falls back to a **trending list** (the first
3 roles in the dataset) and clearly labels the output as a fallback,
rather than silently showing a meaningless "Top-3."

## 6. How to Run

```bash
python3 tech_stack_recommender.py
```

You'll be prompted to enter skills one per line (minimum 3), then
press Enter on a blank line to get your recommendations.

### Example

```
Skill #1: Python
Skill #2: Cloud Computing
Skill #3: Automation
Skill #4:

Your input skills: Python, Cloud Computing, Automation

============================================================
 TOP 3 RECOMMENDED JOB ROLES
============================================================
1. Network Engineer            | Match Score: 43.12%
2. Cloud Architect             | Match Score: 42.96%
3. Site Reliability Engineer   | Match Score: 42.63%
============================================================
```

## 7. Using It Programmatically

You can also call the pipeline directly without the interactive
prompt, e.g. from another script or a notebook:

```python
from tech_stack_recommender import recommend_tech_stack

results, is_fallback = recommend_tech_stack(["Python", "Machine Learning", "Statistics"])
for role, score in results:
    print(role, round(score * 100, 2), "%")
```

## 8. Extending the Dataset

`raw_skills.csv` can be extended with more job roles/skills without
touching any code — the vectorizer automatically rebuilds its
vocabulary from whatever rows are in the file.

## 9. Key Skills Demonstrated

Logic building, pattern matching, feature extraction (TF-IDF),
similarity mathematics (Cosine Similarity), IPO pipeline design, and
cold-start mitigation — the foundational building blocks before
moving on to more advanced collaborative/neural recommenders.
