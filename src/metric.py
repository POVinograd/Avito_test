import numpy as np
import pandas as pd


def ndcg10(df: pd.DataFrame, score_col: str = "score") -> float:
    """Средний NDCG@10 по выдачам, где есть хотя бы одно target > 0.

    Вклад на позиции i (с 1): target / log2(i + 1). Тай-брейк: меньший item_id выше.
    """
    d = df.sort_values(["search_id", score_col, "item_id"], ascending=[True, False, True]).copy()
    d["pos"] = d.groupby("search_id").cumcount() + 1
    d = d[d.pos <= 10]
    d["gain"] = d.target / np.log2(d.pos + 1)
    dcg = d.groupby("search_id").gain.sum()

    ideal = df.sort_values(["search_id", "target"], ascending=[True, False]).copy()
    ideal["pos"] = ideal.groupby("search_id").cumcount() + 1
    ideal = ideal[ideal.pos <= 10]
    ideal["gain"] = ideal.target / np.log2(ideal.pos + 1)
    idcg = ideal.groupby("search_id").gain.sum()

    idcg = idcg[idcg > 0]
    dcg = dcg.reindex(idcg.index).fillna(0.0)
    return float((dcg / idcg).mean())
