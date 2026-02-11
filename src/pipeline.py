from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .utils import safe_literal_eval


def month_to_season(m: int) -> str:
    if m in (12, 1, 2):
        return "winter"
    if m in (3, 4, 5):
        return "spring"
    if m in (6, 7, 8):
        return "summer"
    return "fall"


def load_tmdb(movies_path: str, credits_path: str) -> pd.DataFrame:
    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path, engine="python", on_bad_lines="skip")
    return movies.merge(credits, on="title")


def clean_base(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # keep only positive budget and revenue
    df = df[(df["budget"] > 0) & (df["revenue"] > 0)].copy()

    # parse date, drop bad
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df = df.dropna(subset=["release_date"]).copy()

    df["release_month"] = df["release_date"].dt.month.astype(int)
    df["season"] = df["release_month"].apply(month_to_season)

    return df


def parse_json_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["cast", "crew", "genres", "production_companies"]:
        if col in df.columns:
            df[col] = df[col].apply(safe_literal_eval)
    return df


def add_people_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add cast_score, director_score, writer_score using average revenue in dataset.

    Simple approach (matches notebook logic). For stricter evaluation,
    compute these maps on the training split only.
    """
    df = df.copy()

    # Ensure lists
    df["cast"] = df["cast"].apply(lambda x: x if isinstance(x, list) else [])
    df["crew"] = df["crew"].apply(lambda x: x if isinstance(x, list) else [])

    actor_revenue = defaultdict(list)
    for _, row in df.iterrows():
        for member in row["cast"][:3]:
            name = member.get("name")
            if name:
                actor_revenue[name].append(row["revenue"])
    actor_avg = {a: float(np.mean(v)) for a, v in actor_revenue.items() if len(v) >= 2}

    director_revenue = defaultdict(list)
    writer_revenue = defaultdict(list)
    for _, row in df.iterrows():
        for member in row["crew"]:
            job = member.get("job", "")
            name = member.get("name")
            if not name:
                continue
            if job == "Director":
                director_revenue[name].append(row["revenue"])
            if ("Writer" in job) or ("Screenplay" in job):
                writer_revenue[name].append(row["revenue"])

    director_avg = {d: float(np.mean(v)) for d, v in director_revenue.items() if len(v) >= 2}
    writer_avg = {w: float(np.mean(v)) for w, v in writer_revenue.items() if len(v) >= 2}

    def cast_score(cast_list: List[dict]) -> float:
        vals = []
        for member in cast_list[:3]:
            name = member.get("name")
            if name in actor_avg:
                vals.append(actor_avg[name])
        return float(np.mean(vals)) if vals else 0.0

    def director_score(crew_list: List[dict]) -> float:
        for member in crew_list:
            if member.get("job") == "Director":
                return float(director_avg.get(member.get("name"), 0.0))
        return 0.0

    def writer_score(crew_list: List[dict]) -> float:
        vals = []
        for member in crew_list:
            job = member.get("job", "")
            if ("Writer" in job) or ("Screenplay" in job):
                name = member.get("name")
                if name in writer_avg:
                    vals.append(writer_avg[name])
        return float(np.mean(vals)) if vals else 0.0

    df["cast_score"] = df["cast"].apply(cast_score)
    df["director_score"] = df["crew"].apply(director_score)
    df["writer_score"] = df["crew"].apply(writer_score)

    return df


def add_inflation_adjusted_budget(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["release_year"] = df["release_date"].dt.year.astype(int)

    # Same bucketed factors as notebook (simple placeholder)
    inflation_factor = {2000: 1.54, 2005: 1.39, 2010: 1.25, 2015: 1.12, 2020: 1.00}

    def adjust_budget(row) -> float:
        year = int(row["release_year"])
        factor = next(
            (inflation_factor[y] for y in sorted(inflation_factor.keys()) if year <= y),
            1.0,
        )
        return float(row["budget"]) * float(factor)

    df["budget_adj"] = df.apply(adjust_budget, axis=1)
    return df


def add_other_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["production_proxy"] = df["budget_adj"] * df["runtime"].fillna(0)

    # main genre/studio (optional; not used by final RF cell in notebook)
    if "genres" in df.columns:
        df["main_genre"] = df["genres"].apply(
            lambda x: x[0].get("name") if (isinstance(x, list) and len(x) > 0 and isinstance(x[0], dict)) else None
        )
    if "production_companies" in df.columns:
        df["main_studio"] = df["production_companies"].apply(
            lambda x: x[0].get("name") if (isinstance(x, list) and len(x) > 0 and isinstance(x[0], dict)) else None
        )
    return df


def build_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe ready for model training."""
    df = load_stepwise(df)
    features = [
        "budget_adj",
        "runtime",
        "popularity",
        "vote_average",
        "vote_count",
        "cast_score",
        "director_score",
        "writer_score",
        "production_proxy",
        "season",
        "revenue",
    ]
    df_model = df[features].copy()
    df_model = pd.get_dummies(df_model, columns=["season"], drop_first=True)
    df_model = df_model.dropna(subset=["revenue"])
    return df_model


def load_stepwise(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_base(df)
    df = parse_json_columns(df)
    df = add_inflation_adjusted_budget(df)
    df = add_people_scores(df)
    df = add_other_features(df)
    return df
