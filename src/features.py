import numpy as np
import pandas as pd


def _overlap(q: str, t: str) -> float:
    qs = set(q.split())
    return len(qs & set(t.split())) / (len(qs) + 1e-9)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Признаки, относительные внутри выдачи (оценивается порядок, а не абсолютные значения)."""
    df = df.sort_values("search_id", kind="stable").reset_index(drop=True)
    g = df.groupby("search_id")

    df["n_items"] = g.item_id.transform("size")
    df["logprice"] = np.log1p(df.price)

    for c in ["pctr", "price", "item_age_days"]:
        df[f"{c}_rank"] = g[c].rank(pct=True)
    df["pctr_rank_desc"] = g.pctr.rank(ascending=False, method="first")
    df["pctr_minus_max"] = df.pctr - g.pctr.transform("max")
    df["pctr_minus_mean"] = df.pctr - g.pctr.transform("mean")
    df["pctr_z"] = df.pctr_minus_mean / (g.pctr.transform("std") + 1e-9)
    df["price_rel_median"] = df.price / (g.price.transform("median") + 1)

    df["item_cnt"] = df.groupby("item_id").item_id.transform("size")
    df["loc_cnt"] = df.groupby("location_id").location_id.transform("size")

    df["query"] = df["query"].fillna("").str.lower()
    df["title"] = df["title"].fillna("").str.lower()
    df["title_len"] = df.title.str.len()
    df["query_len"] = df["query"].str.len()
    df["q_overlap"] = [_overlap(q, t) for q, t in zip(df["query"], df["title"])]
    df["q_in_title"] = [int(q in t) for q, t in zip(df["query"], df["title"])]
    df["q_overlap_rank"] = df.groupby("search_id").q_overlap.rank(pct=True)

    df["category"] = df.category.astype("category")
    return df


DROP_COLS = ["search_id", "item_id", "day", "query", "title", "target", "is_train", "location_id"]


def feature_list(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in DROP_COLS]
