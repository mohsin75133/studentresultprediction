# Student Result Predictor

A website that predicts a university student's CGPA category from 6 simple facts, using 5 machine learning models.

Machine Learning Project, Daffodil International University

| Category | CGPA |
|---|---|
| Excellent | 3.50 to 4.00 |
| Good | 3.00 to 3.49 |
| Average | 2.50 to 2.99 |
| At Risk | below 2.50 |

**Inputs:** SGPA of the previous semester, class attendance, daily study hours, daily hours on social media, daily hours on skill development, and probation (yes/no).

## Results

Scores on 167 test students. Precision, recall and F1 are macro averages.

| Model | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| Logistic Regression | 0.479 | 0.463 | 0.555 | 0.452 |
| KNN | 0.587 | 0.463 | 0.456 | 0.451 |
| **Decision Tree (best)** | **0.772** | **0.699** | **0.669** | **0.677** |
| Naive Bayes | 0.653 | 0.582 | 0.503 | 0.491 |
| SVM | 0.647 | 0.564 | 0.539 | 0.548 |
| Always guessing "Excellent" | 0.431 | | | 0.151 |

## Run the website

You need Python 3.11 or newer.

```bash
git clone https://github.com/mohsin75133/studentresultprediction.git
cd studentresultprediction
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

It opens at http://localhost:8501. The trained models are included, so no training is needed.

## Files

| File | What it is |
|---|---|
| `train.ipynb` | Cleaning, training and testing, with a simple explanation of each step |
| `app.py`, `style.css`, `.streamlit/` | The website and its design |
| `models/` | The 5 trained models |
| `Dockerfile.vercel`, `server.py`, `requirements-web.txt`, `vercel.json` | Only for putting the website online with Vercel |
| `results/` | Comparison table, charts and confusion matrices |
| `data/` | The dataset |

## Known limitations

- **The SGPA column has a flaw.** From row 466 of the dataset, SGPA is about 1.1 points lower than CGPA, while before that row the two are close. We kept the data as published. Because of this, some predictions look wrong: an SGPA of 2.80 can give Excellent, while 3.10 gives Good. The notebook shows this with a chart.
- **Few At Risk students.** Only 39 of 833 students are in this category, so the models find it hard to learn.

## Dataset credit

Prama, Tabia Tanzin (2024). *Dataset on Academic Performance of Computer Science Students at Selected Universities in Bangladesh*, Mendeley Data, V2. https://doi.org/10.17632/ns87rtkv58.2. Published under a Creative Commons Attribution licence. The file in `data/` is unchanged.
