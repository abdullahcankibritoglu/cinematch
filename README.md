# 🎬 CineMatch — Hybrid Movie Recommendation System

A production-ready movie recommendation system combining **Collaborative Filtering** and **Content-Based NLP** into a hybrid model, with a live Streamlit demo.

---

## 🎯 Overview

Most recommendation systems use either collaborative filtering or content-based filtering. CineMatch combines both approaches into a weighted hybrid model, addressing key limitations like the cold start problem and popularity bias.

**Dataset**: MovieLens ml-latest-small (100K ratings, 9,742 movies, 610 users) + TMDB API (metadata, posters, cast, keywords)

---

## 🏗️ Architecture

```
User Input (film + user ID)
        │
        ▼
┌─────────────────────────────────────┐
│           Hybrid Engine             │
│                                     │
│  ┌─────────────┐  ┌──────────────┐  │
│  │Content-Based│  │Collaborative │  │
│  │   (TF-IDF + │  │  Filtering   │  │
│  │   Cosine    │  │    (SVD)     │  │
│  │ Similarity) │  │              │  │
│  └──────┬──────┘  └──────┬───────┘  │
│         │   0.4 × sim    │          │
│         │ + 0.6 × cf     │          │
│         └────────┬───────┘          │
│                  ▼                  │
│           Hybrid Score              │
└─────────────────────────────────────┘
        │
        ▼
  Top-N Recommendations
```

---

## 🤖 Models

### Content-Based Filtering
- **Feature Engineering**: Combined soup of overview, genres, cast, director, and keywords
- **Vectorization**: TF-IDF (62,621 unique terms)
- **Similarity**: Cosine similarity across 9,623 films → 9,623×9,623 matrix

### Collaborative Filtering (SVD)
- **Matrix**: User-item rating matrix (581 users × 8,830 movies)
- **Technique**: Truncated SVD (k=50 latent factors) with mean-centering
- **Train/Test Split**: Temporal split — pre-2018 train, 2018 test

### Hybrid System
```
hybrid_score = 0.4 × similarity_score + 0.6 × (cf_score / 5.0)
```
Content-based generates 200 candidate films, CF personalizes the ranking.

---

## 📊 Evaluation Results

| Metric | Score |
|--------|-------|
| RMSE | 0.8512 |
| MAE | 0.6743 |
| Precision@10 | 0.0950 |
| Recall@10 | 0.0353 |

> **Note**: CF metrics are evaluated on 1,407 user-movie pairs from the 2018 test set. Lower Precision/Recall in hybrid reflects the candidate filtering trade-off — content-based narrows the pool before CF re-ranks, producing more explainable recommendations at the cost of raw metric performance.

---

## 🗂️ Project Structure

```
cinematch/
├── data/
│   ├── ml-latest-small/              # MovieLens dataset
│   ├── tmdb_data.csv                 # TMDB metadata (9,621 films)
│   ├── full_movies_processed.csv
│   ├── cosine_sim.npy                # Precomputed similarity matrix
│   └── predicted_df.pkl              # SVD predictions
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory data analysis
│   ├── 02_tmdb.ipynb                 # TMDB API data collection
│   ├── 03_content_based.ipynb        # TF-IDF + cosine similarity
│   ├── 04_collaborative_filtering.ipynb  # SVD + evaluation
│   └── 05_hybrid.ipynb               # Hybrid model
├── app/
│   └── app.py                        # Streamlit application
└── requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/cinematch.git
cd cinematch
pip install -r requirements.txt
```

Add your TMDB API key in `app/app.py`:
```python
API_KEY = "your_tmdb_api_key"
```

---

## 🚀 Usage

```bash
cd app
streamlit run app.py
```

1. Enter a **User ID** (1–610)
2. Select a **movie** you like
3. Click **Get Recommendations**
4. Browse personalized results with similarity scores and posters

---

## 🔑 Key Findings

- **Long-tail distribution**: 37% of users rated fewer than 50 movies — sparse matrix is the core challenge
- **Mean-centering**: Reduced RMSE from 3.14 → 0.85 by removing user rating bias
- **Genre quality gap**: Film-Noir avg 3.92 vs Horror avg 3.26 — niche genres are underrated
- **Hybrid advantage**: CF alone misses cross-genre discoveries; hybrid surfaces films like Monsters, Inc. for a Toy Story fan based on user behavior patterns

---

## 🛠️ Tech Stack

| Layer | Tools |
|-------|-------|
| Data | pandas, numpy |
| NLP | scikit-learn (TF-IDF) |
| ML | scipy (SVD) |
| API | TMDB API |
| Demo | Streamlit, Plotly |

---

## 📈 Possible Improvements

- Implicit feedback (watch history) with ALS model
- FAISS for approximate nearest neighbor search
- Sentence transformers for semantic similarity
- Neural collaborative filtering

---

## 📄 Data Sources

- [MovieLens](https://grouplens.org/datasets/movielens/) — F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets.
- [TMDB](https://www.themoviedb.org/) — Movie metadata, posters, cast information
