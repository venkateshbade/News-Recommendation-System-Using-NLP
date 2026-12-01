# Personalized News Recommendation System Using NLP

## 1. Project Overview

This project implements a Personalized News Recommendation System using Natural Language Processing (NLP) and Machine Learning techniques.

The system recommends news articles to users based on their previously read articles. It uses the Microsoft News Dataset (MIND), which contains news information and user interaction records.

The recommendation system uses two strategies:

- **Content-Based Filtering:** Uses TF-IDF vectorization and cosine similarity to recommend articles based on users' reading history.
- **Popularity-Based Recommendation:** Recommends frequently clicked articles to users who have no reading history (cold-start users).

## 2. Project Objectives

- Analyze and preprocess news article content.
- Convert news articles into numerical representations using TF-IDF.
- Build user interest profiles from previously read articles.
- Generate personalized news recommendations.
- Handle cold-start users using popularity-based recommendations.
- Evaluate recommendation performance using Precision@5 and Recall@5.

## 3. Dataset

This project uses the Microsoft News Dataset (MIND).

The project requires two TSV files:

**1. news.tsv**

Contains news article information.

| Column | Description |
|---|---|
| News_ID | Unique news article identifier |
| Category | Main news category |
| Subcategory | News subcategory |
| Title | News article title |
| Abstract | Short article description |
| URL | Article URL |
| Title_Entities | Entities extracted from title |
| Abstract_Entities | Entities extracted from abstract |

**2. behaviors.tsv**

Contains user interaction information.

| Column | Description |
|---|---|
| Impression_ID | Unique impression identifier |
| User_ID | Unique user identifier |
| Time | Date and time of user interaction |
| History | Previously clicked news article IDs |
| Impressions | Articles displayed to the user and their click labels |

**Click labels:**
- `1` – Article was clicked.
- `0` – Article was not clicked.

## 4. Technologies and Dependencies

The project uses:

- Python
- Pandas
- NumPy
- Scikit-learn
- NLP text preprocessing
- TF-IDF Vectorization
- Cosine Similarity
- Jupyter Notebook

### Dependencies

Install the required libraries:

```bash
pip install numpy pandas scikit-learn jupyter
```

## 5. Project Workflow

### Step 1: Data Loading

Load the `news.tsv` and `behaviors.tsv` datasets using Pandas.

Missing values are replaced with empty strings to simplify text processing and history extraction.

### Step 2: Text Preprocessing

News titles, abstracts, categories, and subcategories are combined into a single text field.

The preprocessing steps include:

- HTML entity decoding.
- HTML tag removal.
- URL removal.
- Lowercase conversion.
- Special character removal.
- Extra whitespace removal.

Negation words such as `no`, `not`, `nor`, and `never` are preserved because they can change the meaning of news content.

### Step 3: TF-IDF Vectorization

TF-IDF (Term Frequency-Inverse Document Frequency) converts news article text into numerical feature vectors.

The implementation uses:

- Maximum features: 20,000
- Unigrams and bigrams
- Minimum document frequency: 2
- Maximum document frequency: 0.95
- Sublinear term frequency scaling
- Float32 data type

The resulting TF-IDF matrix represents the news articles numerically.

### Step 4: User Interest Profile

The user's previously clicked articles are extracted from the History column.

Their TF-IDF vectors are averaged to create a user interest profile.

The system compares this profile with news article vectors using cosine similarity.

### Step 5: Recommendation Generation

The system handles two types of users.

**Warm-Start Users**

Users with previously clicked articles.

- Extract reading history.
- Generate a user interest profile.
- Calculate cosine similarity.
- Exclude previously read articles.
- Recommend the top 5 most similar articles.

**Cold-Start Users**

Users without reading history.

- Calculate article click counts from training data.
- Rank articles based on popularity.
- Recommend the most frequently clicked articles.

### Step 6: Model Evaluation

The dataset is sorted chronologically using the Time column.

An 80:20 chronological split is used:

- 80% Training Data
- 20% Testing Data

The recommendation system is evaluated using:

**Precision@5**

Measures the proportion of the top 5 recommended articles that were actually clicked.

**Recall@5**

Measures the proportion of relevant clicked articles successfully included in the top 5 recommendations.

## 6. Execution Steps

Follow these steps to run the project.

**Step 1:** Clone the repository.

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2:** Navigate to the project directory.

```bash
cd News-Recommendation-System
```

**Step 3:** Install dependencies.

```bash
pip install numpy pandas scikit-learn jupyter
```

**Step 4:** Download the Microsoft News Dataset (MIND) and place the required files in the project directory.

The directory should look like this:

```text
News-Recommendation-System/
│
├── news.tsv
├── behaviors.tsv
├── final.ipynb
├── README.md
└── requirements.txt
```

**Step 5:** Start Jupyter Notebook.

```bash
jupyter notebook
```

**Step 6:** Open `final.ipynb` and execute the cells sequentially.

**Step 7:** Display recommendations for a user.

```python
display_recommendations("U13740", top_n=5)
```

**Step 8:** Evaluate the recommendation system.

```python
results = evaluate_recommendations(test_behaviors)

print(results[["Precision@5", "Recall@5"]].mean())

print(
    results.groupby("User Type")[
        ["Precision@5", "Recall@5"]
    ].mean()
)
```

## 7. Evaluation Metrics

The project evaluates recommendation performance using:

- Precision@5
- Recall@5

The evaluation is also performed separately for warm-start and cold-start users to understand the performance of both recommendation strategies.

## 8. Key Features

- Personalized news recommendations.
- NLP-based news content processing.
- TF-IDF feature extraction.
- Cosine similarity-based article ranking.
- Reading history-based user profiles.
- Cold-start user handling.
- Popularity-based fallback recommendations.
- Previously read article filtering.
- Recommendation performance evaluation.

## 9. Future Improvements

- Implement Sentence Transformers for semantic similarity.
- Explore collaborative filtering using user click behavior.
- Develop a hybrid recommendation approach.
- Incorporate news freshness into recommendation ranking.
- Explore neural news recommendation models such as NRMS.

## 10. Conclusion

This project demonstrates a personalized news recommendation system using NLP and content-based filtering.

TF-IDF and cosine similarity are used to identify news articles related to users' reading interests. Popularity-based recommendations handle users without reading history.

The system demonstrates how natural language processing and user interaction data can be combined to generate personalized news recommendations.
