import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler

from src.config_loader import load_config
from src.synthetic_spark import expand_synthetic_train



def _is_databricks_serverless() -> bool:
    if os.environ.get("TITANIC_FORCE_SKLEARN", "").strip().lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("DATABRICKS_RUNTIME_VERSION"):
        return True
    if os.path.exists("/Volumes") and os.path.exists("/databricks"):
        return True
    return False


def _normalize_storage_path(raw_path: str, default_rel: str) -> str:
    p = (raw_path or "").strip()
    if not p:
        p = default_rel
    if p.startswith("/Volumes/") or p.startswith("dbfs:/Volumes/"):
        return p.replace("dbfs:", "", 1)

    vol_root = os.environ.get(
        "DATABRICKS_VOLUME_DIR",
        "/Volumes/workspace/default/titanic_mlops",
    ).rstrip("/")

    if _is_databricks_serverless():
        cleaned = p
        for prefix in ("dbfs:/", "/dbfs/", "file:/", "/artifacts/", "artifacts/"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
                break
        cleaned = cleaned.lstrip("/")
        if cleaned.startswith("artifacts/"):
            cleaned = cleaned[len("artifacts/"):]
        target = f"{vol_root}/{cleaned}" if cleaned else f"{vol_root}/{default_rel}"
        return target

    return p


def _safe_write_df(df, raw_path: str, fmt: str = "parquet", default_rel: str = "output") -> str:
    target = _normalize_storage_path(raw_path, default_rel)
    if not target.startswith("/Volumes/"):
        parent = os.path.dirname(target)
        if parent:
            Path(parent).mkdir(parents=True, exist_ok=True)
    try:
        df.write.mode("overwrite").format(fmt).save(target)
        return target
    except Exception as exc:
        if "DBFS_DISABLED" in str(exc) or not target.startswith("/tmp/"):
            tmp_target = f"/tmp/titanic_mlops/{default_rel}"
            Path(tmp_target).parent.mkdir(parents=True, exist_ok=True)
            print(f"[WARN] Falha ao salvar em {target} ({exc}); usando {tmp_target}", flush=True)
            df.write.mode("overwrite").format(fmt).save(tmp_target)
            return tmp_target
        raise


def _build_spark(app_name):
    active = SparkSession.getActiveSession()
    if active is not None:
        active.conf.set("spark.sql.shuffle.partitions", "4")
        return active
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

def _load_or_fallback_df(spark, cfg):
    csv_path = cfg.data.raw_csv
    if os.path.exists(csv_path):
        df = spark.read.option("header", True).option("inferSchema", True).csv(csv_path)
    else:
        rows = [
            (1, 0, 22.0, 7.25, 1, 0, "male", "S", 1, 0),
            (2, 1, 38.0, 71.28, 1, 0, "female", "C", 1, 1),
            (3, 1, 26.0, 7.92, 0, 0, "female", "S", 3, 1),
            (4, 0, 35.0, 53.10, 1, 0, "female", "S", 1, 0),
            (5, 0, 28.0, 8.05, 0, 0, "male", "S", 3, 0),
            (6, 1, 31.0, 26.00, 0, 2, "female", "Q", 2, 1),
            (7, 0, 54.0, 51.86, 0, 0, "male", "S", 1, 0),
            (8, 1, 19.0, 30.00, 1, 0, "female", "C", 2, 1),
        ]
        cols = [
            "PassengerId", "Survived", "Age", "Fare", "SibSp",
            "Parch", "Sex", "Embarked", "Pclass", "label_aux"
        ]
        df = spark.createDataFrame(rows, cols).drop("label_aux")

    target = cfg.data.target_col
    return df.withColumn(target, F.col(target).cast("double"))


def _resolve_artifacts_path(raw_path: str, fallback_sub: str) -> str:
    p = (raw_path or "").strip()
    if not p:
        p = f"/artifacts/{fallback_sub}"
    if p.startswith("/artifacts/") or p == "/artifacts":
        if os.environ.get("DATABRICKS_RUNTIME_VERSION") or os.path.exists("/Volumes"):
            vol_base = os.environ.get("DATABRICKS_VOLUME_DIR", "/Volumes/workspace/default/titanic_mlops").rstrip("/")
            rel = p.replace(_normalize_storage_path("/artifacts", "artifacts"), "", 1).lstrip("/")
            return f"{vol_base}/{rel}" if rel else f"{vol_base}/{fallback_sub}"
    return p


def _safe_volume_or_tmp_path(path_str: str, subdir: str) -> str:
    p = (path_str or "").strip()
    if p.startswith("/Volumes/"):
        return p
    if p.startswith("/artifacts/") or p == "/artifacts":
        vol_base = os.environ.get("DATABRICKS_VOLUME_DIR", "/Volumes/workspace/default/titanic_mlops").rstrip("/")
        if os.path.exists("/Volumes") or os.environ.get("DATABRICKS_RUNTIME_VERSION"):
            rel = p.lstrip("/")
            if rel.startswith("artifacts/"):
                rel = rel[len("artifacts/"):]
            return f"{vol_base}/{rel}" if rel else f"{vol_base}/{subdir}"
        return f"/tmp/titanic_mlops/{subdir}"
    return p


def _is_serverless() -> bool:
    return _is_databricks_serverless()

def _compute_numeric_medians(df, num_cols):
    medians = {}
    for c in num_cols:
        if c not in df.columns:
            continue
        col_cast = F.col(c).cast("double")
        clean_df = df.withColumn(c, col_cast)
        try:
            q = clean_df.approxQuantile(c, [0.5], 0.01)
            val = float(q[0]) if q else 0.0
        except Exception:
            row = clean_df.agg(F.expr(f"percentile_approx(`{c}`, 0.5)").alias("med")).first()
            val = float(row["med"]) if row and row["med"] is not None else 0.0
        medians[c] = val
    return medians


def _apply_numeric_imputation(df, medians, suffix="_imp"):
    if df is None or not medians:
        return df
    out = df
    for c, med in medians.items():
        src_col = F.col(c).cast("double")
        out = out.withColumn(
            f"{c}{suffix}",
            F.when(src_col.isNull() | F.isnan(src_col), F.lit(float(med))).otherwise(src_col),
        )
    return out


def _build_pipeline(cfg):
    num_cols = list(cfg.data.features.numeric)
    cat_cols = list(cfg.data.features.categorical)
    target = cfg.data.target_col

    imputed_cols = [f"{c}_imp" for c in num_cols]

    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in cat_cols
    ]
    encoders = [
        OneHotEncoder(inputCols=[f"{c}_idx"], outputCols=[f"{c}_oh"], handleInvalid="keep")
        for c in cat_cols
    ]

    assembler = VectorAssembler(
        inputCols=imputed_cols + [f"{c}_oh" for c in cat_cols],
        outputCol="features",
        handleInvalid="keep",
    )

    lr = LogisticRegression(
        featuresCol="features",
        labelCol=target,
        maxIter=int(cfg.model.max_iter),
        regParam=float(cfg.model.reg_param),
        elasticNetParam=float(cfg.model.elastic_net_param),
    )

    return Pipeline(stages=indexers + encoders + [assembler, lr])


def _read_champion_metric(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return float(json.load(f).get("score", 0.0))
    return None


def _record_rollback(cfg, candidate_score, champion_score, reason, log_path=None):
    if not log_path:
        log_path = _resolve_output_path(cfg.quality_gate.rollback_log_file)
    if os.path.dirname(log_path):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": "ROLLBACK",
        "candidate_score": candidate_score,
        "champion_score": champion_score,
        "reason": reason,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _is_databricks_serverless() -> bool:
    if os.environ.get("TITANIC_FORCE_SKLEARN", "").strip().lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("DATABRICKS_RUNTIME_VERSION"):
        return True
    if os.path.exists("/Volumes") and os.path.exists("/databricks"):
        return True
    return False

def _finish_run(spark, code: int, message: str) -> None:
    try:
        spark.stop()
    except Exception:
        pass
    if _is_databricks_serverless() and int(code or 0) == 0:
        return
    sys.exit(code)

def _ensure_local_dir(dir_path: Path) -> None:
    s = str(dir_path)
    if not s or s.startswith("/Volumes/"):
        return
    try:
        dir_path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if exc.errno == 95 or dir_path.exists():
            return
        raise

def _resolve_output_path(path_str: str) -> str:
    if not path_str:
        return path_str
    override = os.environ.get("SPARK_ARTIFACTS_DIR")
    p = Path(path_str)
    if override:
        base = Path(override)
        if not p.is_absolute():
            rel = Path(*p.parts[1:]) if p.parts and p.parts[0] == "artifacts" else p
            return str(base / rel)
    if not p.is_absolute() and Path("pyspark_mlops").exists() and not Path("src").exists():
        return str(Path("pyspark_mlops") / p)
    return path_str

def _resolve_persistence_paths(cfg):
    p_cfg = getattr(cfg, "persistence", None)
    base = Path(_resolve_output_path(getattr(p_cfg, "local_dir", "artifacts/persistence")))
    champ = str(base / getattr(p_cfg, "champion_blob", "champion_metric.json"))
    rollback = str(base / getattr(p_cfg, "rollback_blob", "rollback_history.jsonl"))
    preds_raw = getattr(p_cfg, "predictions_path", "artifacts/predictions/titanic_predictions.parquet")
    preds_path = _resolve_output_path(preds_raw) if preds_raw else None
    return champ, rollback, preds_path

def _force_volume_predictions_path(raw_path: str) -> str:
    p = (raw_path or "").strip()
    vol_root = os.environ.get(
        "DATABRICKS_VOLUME_DIR",
        os.environ.get("SPARK_ARTIFACTS_DIR", "/Volumes/workspace/default/titanic_mlops"),
    ).rstrip("/")
    if p.startswith("/Volumes/"):
        return p
    cleaned = p
    for prefix in ("dbfs:/", "/dbfs/", "file:/", "/artifacts/", "artifacts/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    cleaned = cleaned.lstrip("/")
    if cleaned.startswith("artifacts/"):
        cleaned = cleaned[len("artifacts/"):]
    if not cleaned:
        cleaned = "predictions/titanic_predictions.parquet"
    return f"{vol_root}/{cleaned}"


def _save_predictions_delta(scored_df, table_name, dry_run=False):
    if not table_name or dry_run or scored_df is None:
        return
    cols = [c for c in ("PassengerId", "prediction", "probability") if c in scored_df.columns]
    out_df = scored_df.select(*cols) if cols else scored_df
    out_df = out_df.withColumn("run_timestamp", F.current_timestamp())
    target = str(table_name).strip()
    if "." in target and not target.startswith((".", "/", "artifacts", "pyspark_mlops")):
        out_path = _force_volume_predictions_path("artifacts/predictions/titanic_predictions.parquet")
    else:
        out_path = _resolve_output_path(target)
    if str(out_path).startswith(("/artifacts/", "artifacts/", "dbfs:/")):
        out_path = _force_volume_predictions_path(str(out_path))
    is_databricks = bool(os.environ.get("DATABRICKS_RUNTIME_VERSION")) or Path("/databricks").exists()
    if str(out_path).startswith("/Volumes/") and not is_databricks:
        out_path = "/tmp/titanic_mlops/predictions/titanic_predictions.parquet"
    if not str(out_path).startswith("/Volumes/"):
        _ensure_local_dir(Path(out_path).parent)
    try:
        out_df.write.mode("overwrite").option("overwriteSchema", "true").parquet(out_path)
    except Exception as exc:
        if "DBFS_DISABLED" in str(exc) or "/artifacts/" in str(out_path):
            vol_fallback = _force_volume_predictions_path("artifacts/predictions/titanic_predictions.parquet")
            print(f"[WARN] Falha ao salvar predições em {out_path} ({exc}); tentando {vol_fallback}", flush=True)
            try:
                out_df.write.mode("overwrite").option("overwriteSchema", "true").parquet(vol_fallback)
            except Exception as exc2:
                tmp_fallback = "/tmp/titanic_mlops/predictions/titanic_predictions.parquet"
                _ensure_local_dir(Path(tmp_fallback).parent)
                print(f"[WARN] Falha no Volume {vol_fallback} ({exc2}); usando {tmp_fallback}", flush=True)
                out_df.write.mode("overwrite").option("overwriteSchema", "true").parquet(tmp_fallback)
        else:
            raise
def _load_inference_df(spark, cfg, fallback_df):
    p_cfg = getattr(cfg, "persistence", None)
    src_path = os.environ.get("INFERENCE_INPUT_PATH") or (
        getattr(p_cfg, "inference_input_path", None) if p_cfg else None
    )
    if not src_path:
        return fallback_df
    s = str(src_path).strip()
    if not s:
        return fallback_df
    if s.endswith(".csv"):
        return spark.read.option("header", "true").option("inferSchema", "true").csv(s)
    if s.endswith(".parquet"):
        return spark.read.parquet(s)
    return spark.table(s)

def run(config_path=None):
    clf = None
    cfg = load_config(config_path)
    spark = _build_spark(cfg.project.name)

    df = _load_or_fallback_df(spark, cfg)
    test_frac = float(cfg.data.test_fraction)
    seed = int(cfg.data.seed)

    df_train_raw, df_test = df.randomSplit([1.0 - test_frac, test_frac], seed=seed)
    df_train = expand_synthetic_train(df_train_raw, cfg)

    syn_cfg = cfg.synthetic_data
    if getattr(syn_cfg, "enabled", False) and getattr(syn_cfg, "output_path", None):
        out_path = _resolve_output_path(syn_cfg.output_path)
        if out_path.startswith("/artifacts/") or out_path == "artifacts" or out_path.startswith("artifacts/"):
            base_vol = os.environ.get("SPARK_ARTIFACTS_DIR", "/Volumes/workspace/default/titanic_mlops").rstrip("/")
            rel = out_path.lstrip("/")
            if rel.startswith("artifacts/"):
                rel = rel[len("artifacts/"):]
            out_path = f"{base_vol}/{rel}" if rel else f"{base_vol}/synthetic_train"
        is_databricks = bool(os.environ.get("DATABRICKS_RUNTIME_VERSION")) or Path("/databricks").exists()
        if out_path.startswith("/Volumes/") and not is_databricks:
            out_path = "/tmp/titanic_mlops/synthetic_train"
        if os.path.dirname(out_path) and not out_path.startswith("/Volumes/"):
            _ensure_local_dir(Path(out_path).parent)
        try:
            df_train.write.mode("overwrite").format(syn_cfg.output_format).save(out_path)
        except Exception as exc:
            if out_path.startswith("/Volumes/"):
                fallback_out = "/tmp/titanic_mlops/synthetic_train"
                _ensure_local_dir(Path(fallback_out).parent)
                print(f"[WARN] Falha ao escrever synthetic_train em {out_path} ({exc}); usando {fallback_out}", flush=True)
                df_train.write.mode("overwrite").format(syn_cfg.output_format).save(fallback_out)
            else:
                raise

    num_cols = list(cfg.data.features.numeric)
    medians = _compute_numeric_medians(df_train, num_cols)
    df_train_imp = _apply_numeric_imputation(df_train, medians)
    df_test_imp = _apply_numeric_imputation(df_test, medians)

    model = None
    try:
        pipeline = _build_pipeline(cfg)
        model = pipeline.fit(df_train_imp)
        preds = model.transform(df_test_imp)

        evaluator = BinaryClassificationEvaluator(
            labelCol=cfg.data.target_col,
            rawPredictionCol="rawPrediction",
            metricName=cfg.quality_gate.metric,
        )
        score = float(evaluator.evaluate(preds))
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        is_py4j_blocked = "Py4JSecurityException" in err_msg or "not whitelisted" in err_msg
        if not _is_serverless() and not is_py4j_blocked:
            raise
        print(f"[WARN] pyspark.ml bloqueado/indisponível ({err_msg}); usando fallback sklearn/pandas.", flush=True)
        import numpy as np
        import pandas as pd
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import Pipeline as SkPipeline
        from sklearn.preprocessing import OneHotEncoder

        target_col = cfg.data.target_col
        pdf_train = df_train.toPandas()
        pdf_test = df_test.toPandas()

        y_train = pdf_train[target_col].astype(int)
        y_test = pdf_test[target_col].astype(int)
        X_train = pdf_train.drop(columns=[target_col])
        X_test = pdf_test.drop(columns=[target_col])

        num_cols = [c for c in list(cfg.data.features.numeric) if c in X_train.columns]
        cat_cols = [c for c in list(cfg.data.features.categorical) if c in X_train.columns]
        use_cols = num_cols + cat_cols if (num_cols or cat_cols) else list(X_train.columns)

        pre = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", SkPipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ], remainder="drop")
        clf = SkPipeline([
            ("pre", pre),
            ("clf", LogisticRegression(
                max_iter=int(cfg.model.max_iter),
                C=1.0 / max(float(cfg.model.reg_param), 1e-6),
            )),
        ])
        clf.fit(X_train[use_cols], y_train)
        proba = clf.predict_proba(X_test[use_cols])[:, 1]
        score = float(roc_auc_score(y_test, proba)) if len(np.unique(y_test)) > 1 else 0.5

    gate = cfg.quality_gate
    champ_path, rollback_path, predictions_table = _resolve_persistence_paths(cfg)
    _ensure_local_dir(Path(champ_path).parent)
    _ensure_local_dir(Path(rollback_path).parent)
    champ_score = _read_champion_metric(champ_path)
    passed_min = score >= float(gate.min_score)
    passed_reg = True if champ_score is None else score >= (champ_score - float(gate.max_regression))

    artifact_dir = _resolve_output_path(cfg.deployment.artifact_dir)
    if passed_min and passed_reg:
        if os.path.exists(artifact_dir):
            shutil.rmtree(artifact_dir)
        if os.path.dirname(artifact_dir):
            os.makedirs(os.path.dirname(artifact_dir), exist_ok=True)
        if model is not None:
            model.write().overwrite().save(artifact_dir)

        # champ_path resolvido via _resolve_persistence_paths(cfg)
        if os.path.dirname(champ_path):
            _ensure_local_dir(Path(champ_path).parent)
        with open(champ_path, "w", encoding="utf-8") as f:
            json.dump({"score": score, "metric": gate.metric}, f, indent=2)

        if clf is not None and os.environ.get("TITANIC_REGISTER_UC", "").strip().lower() in ("1", "true", "yes"):
            try:
                import mlflow
                from mlflow.models import infer_signature

                mlflow.set_registry_uri("databricks-uc")
                uc_model_name = getattr(getattr(cfg, "model", None), "model_name", "workspace.default.titanic_champion")
                sample = X_test[use_cols].head(5)
                signature = infer_signature(sample, clf.predict_proba(sample)[:, 1])
                with mlflow.start_run(run_name="titanic_sklearn_champion"):
                    mlflow.log_metric(str(gate.metric), float(score))
                    mlflow.sklearn.log_model(
                        sk_model=clf,
                        artifact_path="model",
                        signature=signature,
                        input_example=sample,
                        registered_model_name=uc_model_name,
                    )
            except Exception as uc_exc:
                print(f"[WARN] Registro UC falhou (mantendo pipeline/gate): {uc_exc}")

        inference_df = _load_inference_df(spark, cfg, df_test)
        inference_df_imp = _apply_numeric_imputation(inference_df, medians)
        if model is not None:
            scored_preds = model.transform(inference_df_imp)
        elif clf is not None:
            pdf_inf = inference_df_imp.select(*use_cols).toPandas()
            preds = clf.predict(pdf_inf[use_cols])
            scored_preds = inference_df.withColumn("prediction", F.lit(0.0).cast("double"))
            # Mantém schema Spark compatível com _save_predictions_delta; ajuste se precisar de join por id
            import pandas as pd
            scored_pdf = inference_df.toPandas()
            scored_pdf["prediction"] = preds.astype(float)
            scored_preds = spark.createDataFrame(scored_pdf)
        else:
            scored_preds = inference_df.withColumn("prediction", F.lit(0.0).cast("double"))
        _save_predictions_delta(
            scored_preds,
            predictions_table,
            dry_run=getattr(getattr(cfg, "deployment", None), "dry_run", False),
        )
        msg = f"PROMOTED: {gate.metric}={score:.4f} (anterior={champ_score})"
        print(msg, flush=True)
        _finish_run(spark, 0, msg)
    else:
        reason = f"min_score={passed_min}, max_regression={passed_reg}"
        _record_rollback(cfg, score, champ_score, reason, log_path=rollback_path)
        msg = f"ROLLBACK: {gate.metric}={score:.4f} (anterior={champ_score}) -> {reason}"
        print(msg, flush=True)
        _finish_run(spark, 1, msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)
