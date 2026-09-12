# Project 09 - Personalized Learning Path for an Online Education Platform

Recommend the **next course** for each learner with content-based filtering,
collaborative filtering, and a hybrid - evaluated honestly by predicting each
learner's most recent enrollment from their earlier history.

EdTech project from the MIT Professional Education
"Applied AI and Data Science Program".

## What this project answers

1. Can item-item collaborative filtering beat a popularity baseline on
   next-course prediction?
2. Do course content tags (TF-IDF) carry enough signal on their own?
3. What happens to each method when a learner's history is thin?

## Assumptions

- No real LMS export was available, so `data/courses.csv` (24 courses) and
  `data/enrollments.csv` (3,069 interactions, 400 learners, seed 42) are
  **synthetic demo data**.
- Enrollment progress is **implicit feedback**: no explicit ratings; progress
  intensity weights the similarity contributions.
- Evaluation is **temporal**: each learner's latest enrollment is the target;
  earlier interactions are training data. No random splits.
- No prerequisite graph or course versioning in the demo catalog.

## Folder structure

```
project_09_learning_path_recommender/
├── README.md
├── requirements.txt
├── src/
│   ├── main.py                 # runs the full pipeline + saves charts
│   ├── generate_data.py        # recreates the synthetic datasource
│   └── recommender.py          # user-item matrix, CF, content, hybrid, eval
├── data/
│   ├── courses.csv
│   ├── enrollments.csv
│   └── DATA_DOCUMENTATION.md
├── notebook/
│   └── learning_path_recommender.ipynb
└── outputs/                    # charts created by main.py
```

## Install prerequisites

From this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Python program

```bash
python src/main.py
```

Console output shows the matrix density, the temporal holdout comparison of
all four methods, an example recommendation list for a sample learner - and
four charts in `outputs/`: `course_popularity.png`,
`method_comparison.png`, `completion_by_subject_level.png`,
`learner_activity.png`.

## Run the notebook

```bash
jupyter notebook notebook/learning_path_recommender.ipynb
```

## Optional: recreate the data

```bash
python src/generate_data.py
```

## Key observations (what the output means)

- **Collaborative filtering wins the holdout**: hit rate@5 0.462 versus
  popularity 0.400 and content tags 0.388; the hybrid 0.460 with the best
  ranking quality (MRR@5 0.227).
- Content-based filtering is **not automatically a cold-start savior** here:
  for the 92 thin-history learners (2-3 prior courses) it scores 0.250,
  *below* popularity 0.315 and CF 0.402 - tags are too coarse to beat
  co-engagement patterns, so "use content when history is thin" must be
  **measured, not assumed**.
- The catalog structure drives the baselines: popularity alone already hits
  40% because learners concentrate on 1-2 subjects - a recommender must beat
  *that*, not a random guess.
- Completion heatmaps show difficulty fit matters: advanced/specialist
  courses complete worst, so recommendations should respect the learner's
  skill ladder, not just subject taste (the generator models exactly this).
- Hit rate@5 ~0.46 means **more than half of next enrollments are missed**
  by every method - a production system needs session-based real-time
  updates, not just a nightly batch score.

## Improvements / next steps

- Prerequisite-aware ranking: filter CF candidates by level ladder.
- Blend explicit completions/scores as positive feedback, not just progress.
- Session-based (sequential) recommendations within a single visit.
- Diversity constraints so the top-5 is not five variants of one subject.
- Offline-to-online evaluation: A/B test the hybrid before shipping.
