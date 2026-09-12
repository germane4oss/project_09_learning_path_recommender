"""Generate synthetic learner/course data for the learning-path recommender demo.

Two CSVs under data/:
  courses.csv      - 48 courses (6 subjects x 4 levels) with tags, difficulty, length
  enrollments.csv  - learner-course interactions with progress, completion, score

Learners have subject affinities and a skill level; enrollments concentrate on
their favorite subjects, and completion/score reflect difficulty fit. Seed 42.
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SUBJECTS = {
    "data_science": ["python", "statistics", "machine learning", "data wrangling", "visualization"],
    "web_development": ["javascript", "html", "css", "react", "apis"],
    "design": ["typography", "color theory", "wireframing", "prototyping", "usability"],
    "business": ["strategy", "finance basics", "marketing", "negotiation", "operations"],
    "languages": ["vocabulary", "grammar", "listening", "speaking", "pronunciation"],
    "cloud": ["networking", "containers", "linux", "serverless", "monitoring"],
}
LEVELS = ["beginner", "intermediate", "advanced", "specialist"]
N_LEARNERS = 400


def build_courses():
    rng = np.random.default_rng(SEED)
    rows = []
    course_id = 1
    for subject, tags in SUBJECTS.items():
        for li, level in enumerate(LEVELS):
            chosen = list(rng.choice(tags, size=3, replace=False))
            rows.append({
                "course_id": course_id,
                "course_title": f"{subject.replace('_', ' ').title()} - {level.title()}",
                "subject": subject,
                "level": level,
                "difficulty": li + 1 + rng.integers(0, 2),
                "duration_hours": int(rng.integers(6, 30)),
                "tags": ", ".join(chosen),
            })
            course_id += 1
    return pd.DataFrame(rows)


def build_interactions(courses):
    rng = np.random.default_rng(SEED + 1)
    learners = []
    enrollments = []
    start = pd.Timestamp("2023-01-01")
    end = pd.Timestamp("2024-09-30")
    span_days = (end - start).days

    for learner_id in range(1, N_LEARNERS + 1):
        affinity = rng.dirichlet(np.ones(len(SUBJECTS)) * 1.2)
        skill = rng.uniform(1, 4)
        n_courses = int(rng.integers(3, 13))
        weights = affinity[courses["subject_code"].to_numpy()] * np.exp(
            -0.4 * (courses["difficulty"].to_numpy() - skill) ** 2)
        chosen_idx = rng.choice(len(courses), size=n_courses, replace=False,
                                p=weights / weights.sum())
        dates = np.sort(rng.integers(0, span_days, size=n_courses))
        for pos, idx in enumerate(chosen_idx):
            course = courses.iloc[idx]
            fit = 1 - abs(skill - course["difficulty"]) / 4
            progress = np.clip(rng.normal(55 + 35 * fit, 20), 5, 100)
            completed = int(progress >= 80 and rng.random() < 0.55 + 0.4 * fit)
            score = np.clip(rng.normal(55 + 30 * fit + 10 * completed, 8), 0, 100)
            enrollments.append({
                "learner_id": learner_id,
                "course_id": int(course["course_id"]),
                "enrollment_date": (start + pd.Timedelta(days=int(dates[pos]))).date(),
                "progress_pct": round(float(progress), 1),
                "completed": completed,
                "score": round(float(score), 1),
            })
        learners.append({"learner_id": learner_id, "n_courses": n_courses})

    enroll = pd.DataFrame(enrollments).sort_values(
        ["learner_id", "enrollment_date"]).reset_index(drop=True)
    return enroll, pd.DataFrame(learners)


def generate_dataset():
    DATA_DIR.mkdir(exist_ok=True)
    courses = build_courses()
    courses["subject_code"] = courses["subject"].map({s: i for i, s in enumerate(SUBJECTS)})
    enroll, learners = build_interactions(courses)
    courses.drop(columns=["subject_code"]).to_csv(DATA_DIR / "courses.csv", index=False)
    enroll.to_csv(DATA_DIR / "enrollments.csv", index=False)
    return courses.drop(columns=["subject_code"]), enroll


if __name__ == "__main__":
    courses, enroll = generate_dataset()
    print(f"wrote courses.csv ({len(courses)} courses) and enrollments.csv "
          f"({len(enroll)} interactions, {enroll['learner_id'].nunique()} learners)")
    print(f"  avg courses per learner: {enroll.groupby('learner_id').size().mean():.1f}")
    print(f"  completion rate: {enroll['completed'].mean():.3f}")
