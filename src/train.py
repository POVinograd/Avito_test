"""Обучение LightGBM lambdarank: валидация по последнему дню train, затем дообучение на всём train.

Запуск:
    python src/train.py --data data --out submission.csv
"""
import argparse
import os

import lightgbm as lgb
import pandas as pd

from features import build_features, feature_list
from metric import ndcg10

PARAMS = dict(
    objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
    label_gain=[0, 1, 0, 3],  # линейный gain: target как есть (по умолчанию было бы 2^t - 1)
    lambdarank_truncation_level=20,
    learning_rate=0.03, num_leaves=31, min_child_samples=100, lambda_l2=10,
    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, seed=42, verbose=-1,
)


def make_ds(d, feats):
    return lgb.Dataset(d[feats], d.target.astype(int), group=d.groupby("search_id").size().values)


def main(data_dir: str, out: str):
    train = pd.read_csv(os.path.join(data_dir, "train.csv.gz"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv.gz"))
    sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))

    test["target"] = float("nan")
    df = pd.concat([train.assign(is_train=1), test.assign(is_train=0)], ignore_index=True)
    df = build_features(df)
    feats = feature_list(df)

    # валидация по времени: последний день train
    val_day = df[df.is_train == 1].day.max()
    tr = df[(df.is_train == 1) & (df.day < val_day)]
    val = df[(df.is_train == 1) & (df.day == val_day)].copy()

    model = lgb.train(PARAMS, make_ds(tr, feats), num_boost_round=2000,
                      valid_sets=[make_ds(val, feats)],
                      callbacks=[lgb.early_stopping(100), lgb.log_evaluation(50)])

    val["score"] = val.pctr
    print("val NDCG@10, baseline pctr:", ndcg10(val))
    val["score"] = model.predict(val[feats], num_iteration=model.best_iteration)
    print("val NDCG@10, LightGBM     :", ndcg10(val))

    # финальная модель на всём train
    n_rounds = int(model.best_iteration * 1.1)
    final = lgb.train(PARAMS, make_ds(df[df.is_train == 1], feats), num_boost_round=n_rounds)

    te = df[df.is_train == 0].copy()
    te["score"] = final.predict(te[feats])
    sub = sample[["search_id", "item_id"]].merge(
        te[["search_id", "item_id", "score"]], on=["search_id", "item_id"], how="left")
    assert sub.score.notna().all() and len(sub) == len(sample)
    sub.to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()
    main(a.data, a.out)
