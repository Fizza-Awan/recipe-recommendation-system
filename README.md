# 🍳 Recipe Recommendation System

A content-based recommendation engine built with **Apache Spark (PySpark)** that suggests similar recipes by comparing ingredient profiles using **TF-IDF vectorization** and **Cosine Similarity**.

---

## 📌 Project Overview

Given a recipe, the system finds other recipes with the most similar ingredient combinations. It uses distributed computing via Spark to vectorize ingredient text and computes both standard and centered cosine similarity scores between recipe pairs.

---

## ✨ Features

- **Distributed processing** with PySpark SparkSession and DataFrame API
- **TF-IDF vectorization** of recipe ingredients using `HashingTF` + `IDF`
- **Cosine Similarity** — pairwise recipe comparison via custom PySpark UDF
- **Centered Cosine Similarity** — mean-centered vectors for improved recommendations
- Content-based filtering (no user ratings needed — ingredient-driven only)

---

## 🤖 How It Works

```
recipes.csv
    │
    ▼
Tokenize ingredients → words array
    │
    ▼
HashingTF → sparse feature vectors (100 features)
    │
    ▼
IDF → TF-IDF weighted vectors
    │
    ▼
Cosine Similarity UDF → pairwise similarity scores
    │
    ▼
Centered Cosine Similarity UDF → mean-centered scores
    │
    ▼
Top-N similar recipes
```

---

## 📐 Similarity Functions

### Standard Cosine Similarity
```python
def cosine_similarity(vec1, vec2):
    dot_product = float(vec1.dot(vec2))
    norm1 = float(vec1.norm(2))
    norm2 = float(vec2.norm(2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)
```

### Centered Cosine Similarity
```python
def centered_cosine_similarity(vec1, vec2):
    # Subtracts mean from each vector before computing cosine similarity
    # Reduces bias from very common ingredients
```

Both are registered as PySpark UDFs for distributed execution across the Spark cluster.

---

## 📊 Sample Output

| Recipe A | Recipe B | Similarity Score |
|----------|----------|-----------------|
| Poppy Seed Bread | Raisin Brown Bread | 0.339 |

---

## 🛠️ Tech Stack

- **Language:** Python
- **Big Data:** Apache Spark (PySpark) — SparkSession, DataFrame API
- **ML:** PySpark ML — `Tokenizer`, `HashingTF`, `IDF`
- **Custom Logic:** PySpark UDFs for cosine and centered cosine similarity

---

## 📁 Project Structure

```
RecipeRecommendationSystem/
├── RS.ipynb          # Main Jupyter notebook — full pipeline
├── recipes.csv       # Dataset (recipeNames, ingredients, all_ingredients)
└── README.md
```

---

## 🚀 How to Run

### Prerequisites
```bash
pip install pyspark
```

### Run
```bash
jupyter notebook RS.ipynb
```

> Run cells top to bottom. Spark session initializes automatically. Pass any recipe name to get back a ranked list of similar recipes.

---

## 📊 Dataset

**recipes.csv** — Recipe data with columns:
- `recipeNames` — name of the recipe
- `ingredients` — raw ingredient text
- `all_ingredients` — combined/cleaned ingredient list
