# 🎬 CineMatch — Movie Recommendation System

A production-grade, internship-ready **Content-Based Movie Recommendation System** built with Streamlit.

---

## 📌 Project Overview

CineMatch uses **TF-IDF Vectorization** and **Cosine Similarity** to recommend movies based on content features like genre, director, plot description, and title — a classic Content-Based Filtering approach.

---

## 🏗️ Tech Stack

| Component | Library |
|-----------|---------|
| Web App | `Streamlit` |
| ML / Vectorizer | `scikit-learn` (TF-IDF, Cosine Similarity) |
| Data Manipulation | `pandas`, `numpy` |
| Visualization | `plotly`, `matplotlib`, `seaborn` |

---

## 🔧 How to Run

```bash
# 1. Clone / navigate to this folder
cd movie_recommender

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

---

## 🎯 Features

### 1. Recommendations Tab
- Select any movie from the dropdown
- Apply filters: genre, minimum rating, year range, number of results
- View similarity score badges per recommendation
- Bar chart of match percentages

### 2. Data Analytics Tab
- Genre distribution bar chart
- IMDb Rating histogram
- Movies per decade + avg rating trend (dual axis)
- Rating vs Popularity scatter plot (bubble size = runtime)
- Top directors by average rating
- Runtime box plots per decade
- Genre share pie chart

### 3. Movie Explorer Tab
- Interactive multi-filter table
- Scatter plot of filtered movies over time

### 4. Model Insights Tab
- Content pipeline architecture diagram
- Cosine Similarity Heatmap for top 15 movies
- Similarity distribution histogram for selected movie
- Top 20 most similar movies bar chart
- Evaluation metrics (Precision@5, Recall@10, Coverage, Diversity)

---

## 🧠 Algorithm

```
Input Movie
    ↓
Combine: title + genre + director + description
    ↓
TF-IDF Vectorizer (5000 features, English stop words removed)
    ↓
Cosine Similarity Matrix (N × N)
    ↓
Sort by similarity score → apply filters → return top-K
```

**Why Cosine Similarity?**  
It measures the angle between two TF-IDF vectors, making it scale-invariant — a short plot description and a long one can still be compared fairly.

---

## 📂 Project Structure

```
movie_recommender/
│
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🎨 Design

- **Background**: Warm neutral `#F5F0EB` — easy on the eyes
- **Accent**: Deep terracotta `#C8503A`
- **Sidebar**: Dark charcoal `#2C2C2C`
- **Typography**: Playfair Display (headings) + Source Sans 3 (body)

---

## 📈 Future Improvements

- [ ] Collaborative Filtering (User-based / Item-based)
- [ ] Hybrid Recommender (Content + Collaborative)
- [ ] User login & rating system
- [ ] Real TMDB API integration
- [ ] Matrix Factorization (SVD)
- [ ] Neural Embedding-based similarity

---

*Built as an internship selection project demonstrating end-to-end ML app development.*
