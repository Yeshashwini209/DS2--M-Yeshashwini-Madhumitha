from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

# Models (all scikit-learn, to keep this runnable on Windows/Python 3.13 without extra compiled deps)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.exceptions import ConvergenceWarning


ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "Micro-credit-Data-file (1).csv"
DATA_DICT_XLSX = ROOT / "Micro-credit-card-Data-Description (1).xlsx"
ARTIFACTS_DIR = ROOT / "microcredit_project" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*did not converge.*")
warnings.filterwarnings("ignore", category=ConvergenceWarning)


@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    b2 = np.where(np.abs(b) < 1e-9, np.nan, b)
    return a / b2


def add_derived_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering based on domain hints + time windows (30 vs 90).
    Works on raw dataframe BEFORE preprocessing.
    """
    df = df_in.copy()

    # Parse pdate (loan issue date) -> calendar features
    if "pdate" in df.columns:
        pdate = pd.to_datetime(df["pdate"], errors="coerce")
        df["pdate_year"] = pdate.dt.year
        df["pdate_month"] = pdate.dt.month
        df["pdate_day"] = pdate.dt.day
        df["pdate_dayofweek"] = pdate.dt.dayofweek
        df["pdate_is_month_start"] = pdate.dt.is_month_start.astype("float")
        df["pdate_is_month_end"] = pdate.dt.is_month_end.astype("float")

    # Replace clearly-invalid "days since last recharge" values with NaN.
    # Observed in sample: enormous values (likely data issues).
    for col in ("last_rech_date_ma", "last_rech_date_da"):
        if col in df.columns:
            x = pd.to_numeric(df[col], errors="coerce")
            df[col] = x.mask((x < 0) | (x > 3650))  # cap at ~10 years, else treat as missing

    # Window deltas/ratios: 30 vs 90 (recency and acceleration)
    def _delta(a: str, b: str, out: str) -> None:
        if a in df.columns and b in df.columns:
            df[out] = pd.to_numeric(df[a], errors="coerce") - pd.to_numeric(df[b], errors="coerce")

    def _ratio(a: str, b: str, out: str) -> None:
        if a in df.columns and b in df.columns:
            num = pd.to_numeric(df[a], errors="coerce").to_numpy(dtype="float64", copy=False)
            den = pd.to_numeric(df[b], errors="coerce").to_numpy(dtype="float64", copy=False)
            df[out] = _safe_div(num, den)

    _delta("daily_decr30", "daily_decr90", "daily_decr30_minus_90")
    _ratio("daily_decr30", "daily_decr90", "daily_decr30_div_90")

    _delta("rental30", "rental90", "rental30_minus_90")
    _ratio("rental30", "rental90", "rental30_div_90")

    _delta("cnt_ma_rech30", "cnt_ma_rech90", "cnt_ma_rech30_minus_90")
    _ratio("cnt_ma_rech30", "cnt_ma_rech90", "cnt_ma_rech30_div_90")

    _delta("sumamnt_ma_rech30", "sumamnt_ma_rech90", "sumamnt_ma_rech30_minus_90")
    _ratio("sumamnt_ma_rech30", "sumamnt_ma_rech90", "sumamnt_ma_rech30_div_90")

    _delta("cnt_loans30", "cnt_loans90", "cnt_loans30_minus_90")
    _ratio("cnt_loans30", "cnt_loans90", "cnt_loans30_div_90")

    _delta("amnt_loans30", "amnt_loans90", "amnt_loans30_minus_90")
    _ratio("amnt_loans30", "amnt_loans90", "amnt_loans30_div_90")

    _delta("payback30", "payback90", "payback30_minus_90")
    _ratio("payback30", "payback90", "payback30_div_90")

    # Approx repayment rate features (how much of loan amount got paid back)
    _ratio("payback30", "amnt_loans30", "repay_rate30")
    _ratio("payback90", "amnt_loans90", "repay_rate90")

    # Loan size flags (problem statement mentions only 5 or 10, but data may show 6/12 due to aggregation)
    if "maxamnt_loans30" in df.columns:
        x = pd.to_numeric(df["maxamnt_loans30"], errors="coerce")
        df["loan30_is_5"] = (x == 6).astype("float")  # observed in data: maxamnt_loans30 appears as 6/12
        df["loan30_is_10"] = (x == 12).astype("float")

    if "maxamnt_loans90" in df.columns:
        x = pd.to_numeric(df["maxamnt_loans90"], errors="coerce")
        df["loan90_is_5"] = (x == 6).astype("float")
        df["loan90_is_10"] = (x == 12).astype("float")

    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler(with_centering=True)),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def _needs_calibration(est: BaseEstimator) -> bool:
    return not hasattr(est, "predict_proba")


def make_pipeline(model: BaseEstimator, X_example: pd.DataFrame) -> Pipeline:
    pre = build_preprocessor(X_example)
    if _needs_calibration(model):
        model = CalibratedClassifierCV(model, method="sigmoid", cv=3)
    return Pipeline(
        steps=[
            ("fe", FunctionTransformer(add_derived_features, validate=False)),
            ("pre", pre),
            ("model", model),
        ]
    )


def read_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    # Drop the index-like first column if present
    if df.columns[0].lower().startswith("unnamed") or df.columns[0] == "":
        df = df.drop(columns=[df.columns[0]])
    return df


def make_splits(df: pd.DataFrame, seed: int = 42) -> SplitData:
    y = df["label"].astype(int)
    X = df.drop(columns=["label"])

    # Identifiers: msisdn is a phone number -> high-cardinality id, not useful for generalization
    if "msisdn" in X.columns:
        X = X.drop(columns=["msisdn"])

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.40, random_state=seed, stratify=y
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp
    )
    return SplitData(X_train, X_valid, X_test, y_train, y_valid, y_test)


def compute_metrics(y_true: np.ndarray, p1: np.ndarray, threshold: float = 0.5) -> dict:
    p1 = np.clip(p1, 1e-9, 1 - 1e-9)
    y_pred = (p1 >= threshold).astype(int)
    return {
        "log_loss": float(log_loss(y_true, np.vstack([1 - p1, p1]).T)),
        "roc_auc": float(roc_auc_score(y_true, p1)),
        "avg_precision": float(average_precision_score(y_true, p1)),
        "brier": float(brier_score_loss(y_true, p1)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def model_zoo(random_state: int) -> list[tuple[str, BaseEstimator, dict]]:
    """
    Returns list of (name, estimator, param_distributions).
    We'll sample 5 hyperparameter configs per model family => 9 families * 5 = 45 candidates.

    IMPORTANT: default zoo is chosen to be scalable on ~200k rows.
    Slow models (RBF SVC with probability, MLP) are excluded by default.
    """
    zoo: list[tuple[str, BaseEstimator, dict]] = []

    zoo.append(
        (
            "logreg",
            LogisticRegression(max_iter=1500, class_weight="balanced", n_jobs=None),
            {
                "model__C": np.logspace(-3, 2, 50),
                "model__solver": ["lbfgs", "saga"],
            },
        )
    )
    zoo.append(
        (
            "sgd_logloss",
            SGDClassifier(loss="log_loss", class_weight="balanced", random_state=random_state),
            {
                "model__alpha": np.logspace(-6, -2, 60),
                "model__penalty": ["l2", "l1", "elasticnet"],
                "model__l1_ratio": np.linspace(0.0, 1.0, 11),
            },
        )
    )
    zoo.append(
        (
            "rf",
            RandomForestClassifier(
                n_estimators=250,
                random_state=random_state,
                n_jobs=-1,
                class_weight="balanced_subsample",
                bootstrap=True,
            ),
            {
                "model__max_depth": [None, 4, 6, 8, 10, 14],
                "model__min_samples_leaf": [1, 2, 5, 10, 20],
                "model__max_features": ["sqrt", "log2", 0.4, 0.6, 0.8],
                "model__max_samples": [0.4, 0.6, 0.8],
            },
        )
    )
    zoo.append(
        (
            "extratrees",
            ExtraTreesClassifier(
                n_estimators=400,
                random_state=random_state,
                n_jobs=-1,
                class_weight="balanced",
            ),
            {
                "model__max_depth": [None, 6, 10, 14, 18],
                "model__min_samples_leaf": [1, 2, 5, 10],
                "model__max_features": ["sqrt", "log2", 0.4, 0.7],
            },
        )
    )
    zoo.append(
        (
            "hgb",
            HistGradientBoostingClassifier(
                random_state=random_state, class_weight="balanced"
            ),
            {
                "model__learning_rate": np.linspace(0.02, 0.25, 25),
                "model__max_depth": [None, 3, 5, 7, 9],
                "model__max_leaf_nodes": [15, 31, 63, 127],
                "model__min_samples_leaf": [10, 20, 50, 100],
            },
        )
    )
    zoo.append(
        (
            "gb",
            GradientBoostingClassifier(random_state=random_state),
            {
                "model__learning_rate": np.linspace(0.02, 0.3, 30),
                "model__max_depth": [2, 3, 4, 5],
                "model__subsample": [0.6, 0.8, 1.0],
            },
        )
    )
    zoo.append(
        (
            "adaboost",
            AdaBoostClassifier(random_state=random_state),
            {
                "model__n_estimators": [100, 200, 400, 600],
                "model__learning_rate": np.linspace(0.01, 1.0, 50),
            },
        )
    )
    zoo.append(
        (
            "linearsvc",
            LinearSVC(class_weight="balanced", random_state=random_state),
            {
                "model__C": np.logspace(-3, 2, 60),
            },
        )
    )
    zoo.append(
        (
            "svc_rbf_slow",
            SVC(probability=True, class_weight="balanced", random_state=random_state),
            {
                "model__C": np.logspace(-2, 2, 40),
                "model__gamma": ["scale", "auto"],
            },
        )
    )

    # Add a few non-tuned baselines (not part of the "45 tuned", but logged)
    zoo.extend(
        [
            ("knn_base", KNeighborsClassifier(n_neighbors=25), {}),
            ("dt_base", DecisionTreeClassifier(random_state=random_state, class_weight="balanced"), {}),
            ("gnb_base", GaussianNB(), {}),
            ("lda_base", LinearDiscriminantAnalysis(), {}),
            ("qda_base", QuadraticDiscriminantAnalysis(), {}),
        ]
    )
    return zoo


def evaluate_candidates(
    splits: SplitData,
    seed: int = 42,
    tuned_per_family: int = 5,
    include_slow: bool = False,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    results: list[dict] = []

    zoo = model_zoo(seed)
    X_train, y_train = splits.X_train, splits.y_train
    X_valid, y_valid = splits.X_valid, splits.y_valid

    for family_name, estimator, param_dist in zoo:
        if (not include_slow) and family_name.endswith("_slow"):
            continue
        base_pipe = make_pipeline(estimator, X_train)

        # If param_dist empty => run once (baseline)
        if not param_dist:
            print(f"[baseline] {family_name}", flush=True)
            pipe = base_pipe
            pipe.fit(X_train, y_train)
            p1 = pipe.predict_proba(X_valid)[:, 1]
            m = compute_metrics(y_valid.to_numpy(), p1)
            results.append(
                {
                    "family": family_name,
                    "candidate_id": f"{family_name}__base",
                    **m,
                    "params": {},
                }
            )
            continue

        sampler = list(
            ParameterSampler(param_dist, n_iter=tuned_per_family, random_state=rng)
        )
        for i, params in enumerate(sampler, start=1):
            print(f"[tune] {family_name} {i}/{tuned_per_family}", flush=True)
            pipe = base_pipe.set_params(**params)
            pipe.fit(X_train, y_train)
            p1 = pipe.predict_proba(X_valid)[:, 1]
            m = compute_metrics(y_valid.to_numpy(), p1)
            results.append(
                {
                    "family": family_name,
                    "candidate_id": f"{family_name}__cand{i:02d}",
                    **m,
                    "params": params,
                }
            )

    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(["log_loss", "f1"], ascending=[True, False]).reset_index(drop=True)
    return df_res


def crossval_refit_best(
    splits: SplitData, leaderboard: pd.DataFrame, top_k: int = 5, seed: int = 42
) -> tuple[Pipeline, pd.DataFrame]:
    X_train = splits.X_train
    y_train = splits.y_train
    X_valid = splits.X_valid
    y_valid = splits.y_valid
    X_tv = pd.concat([X_train, X_valid], axis=0)
    y_tv = pd.concat([y_train, y_valid], axis=0)

    rows = leaderboard.head(top_k).to_dict(orient="records")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    cv_rows: list[dict] = []
    best_pipe: Pipeline | None = None
    best_cv_logloss = math.inf

    for r in rows:
        family = r["family"]
        params = r["params"]

        # rebuild estimator object from family name
        fam_map = {name: (est, dist) for name, est, dist in model_zoo(seed)}
        est = fam_map[family][0]
        pipe = make_pipeline(est, X_train)
        if params:
            pipe = pipe.set_params(**params)

        fold_metrics: list[float] = []
        for tr_idx, te_idx in cv.split(X_tv, y_tv):
            X_tr, X_te = X_tv.iloc[tr_idx], X_tv.iloc[te_idx]
            y_tr, y_te = y_tv.iloc[tr_idx], y_tv.iloc[te_idx]
            pipe.fit(X_tr, y_tr)
            p1 = pipe.predict_proba(X_te)[:, 1]
            fold_metrics.append(
                float(log_loss(y_te.to_numpy(), np.vstack([1 - p1, p1]).T))
            )

        cv_logloss = float(np.mean(fold_metrics))
        cv_rows.append(
            {
                "candidate_id": r["candidate_id"],
                "family": family,
                "cv_log_loss_mean": cv_logloss,
                "cv_log_loss_folds": fold_metrics,
            }
        )

        if cv_logloss < best_cv_logloss:
            best_cv_logloss = cv_logloss
            best_pipe = pipe

    assert best_pipe is not None
    best_pipe.fit(X_tv, y_tv)
    return best_pipe, pd.DataFrame(cv_rows).sort_values("cv_log_loss_mean").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tuned-per-family", type=int, default=5)
    parser.add_argument("--include-slow", action="store_true", help="Include very slow models (RBF SVC).")
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=0,
        help="If >0, subsample rows for a quick run (keeps class stratification).",
    )
    args = parser.parse_args()

    start = datetime.now()
    df = read_data()
    print(f"Loaded rows={df.shape[0]:,} cols={df.shape[1]}", flush=True)

    # Basic sanity checks
    assert "label" in df.columns
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"]).copy()

    if args.sample_rows and args.sample_rows > 0 and args.sample_rows < df.shape[0]:
        # stratified subsample for quick iterations
        df, _ = train_test_split(
            df,
            train_size=args.sample_rows,
            random_state=args.seed,
            stratify=df["label"].astype(int),
        )

    splits = make_splits(df, seed=args.seed)

    leaderboard = evaluate_candidates(
        splits,
        seed=args.seed,
        tuned_per_family=args.tuned_per_family,
        include_slow=args.include_slow,
    )
    leaderboard_path = ARTIFACTS_DIR / "leaderboard_valid.csv"
    leaderboard.to_csv(leaderboard_path, index=False)

    best_pipe, cv_table = crossval_refit_best(splits, leaderboard, top_k=5, seed=args.seed)
    cv_table_path = ARTIFACTS_DIR / "cv_top5.csv"
    cv_table.to_csv(cv_table_path, index=False)

    # Final test evaluation
    p1_test = best_pipe.predict_proba(splits.X_test)[:, 1]
    test_metrics = compute_metrics(splits.y_test.to_numpy(), p1_test)

    # Save model + metadata
    model_path = ARTIFACTS_DIR / "best_model.joblib"
    joblib.dump(best_pipe, model_path)

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": (datetime.now() - start).total_seconds(),
        "data_csv": str(DATA_CSV),
        "n_rows": int(df.shape[0]),
        "n_features_raw": int(df.shape[1] - 1),
        "split_sizes": {
            "train": int(splits.X_train.shape[0]),
            "valid": int(splits.X_valid.shape[0]),
            "test": int(splits.X_test.shape[0]),
        },
        "best_model_path": str(model_path),
        "valid_leaderboard_path": str(leaderboard_path),
        "cv_table_path": str(cv_table_path),
        "test_metrics": test_metrics,
    }
    meta_path = ARTIFACTS_DIR / "run_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("Saved:")
    print(" -", leaderboard_path)
    print(" -", cv_table_path)
    print(" -", model_path)
    print(" -", meta_path)
    print("\nFinal TEST metrics:")
    for k, v in test_metrics.items():
        print(f"{k:>14}: {v:.6f}")


if __name__ == "__main__":
    main()

