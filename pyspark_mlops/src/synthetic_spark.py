import math
from pyspark.sql import functions as F


def _uniform_from_hash(col_expr, salt):
    # Mapeia hash 64-bit para (0, 1) evitando 0.0 no log da transformada Box-Muller
    h = F.abs(F.xxhash64(col_expr, F.lit(int(salt)))).cast("double")
    max_val = float((1 << 63) - 1)
    return (h + F.lit(1.0)) / F.lit(max_val + 2.0)


def _normal_from_hash(seed_col, salt):
    u1 = _uniform_from_hash(seed_col, salt)
    u2 = _uniform_from_hash(seed_col, salt + 7919)
    return F.sqrt(F.lit(-2.0) * F.log(u1)) * F.cos(F.lit(2.0 * math.pi) * u2)


def expand_synthetic_train(df_train, cfg):
    syn = cfg.synthetic_data
    if not getattr(syn, "enabled", False):
        return df_train

    factor = int(syn.scale_factor)
    seed = int(syn.seed)

    row_key = (
        F.col("PassengerId").cast("string")
        if "PassengerId" in df_train.columns
        else F.monotonically_increasing_id().cast("string")
    )

    expanded = (
        df_train.withColumn("_copy_id", F.explode(F.sequence(F.lit(0), F.lit(factor - 1))))
        .withColumn("_row_key", row_key)
    )

    age_z = _normal_from_hash(
        F.concat_ws("::", F.lit(seed), F.col("_row_key"), F.col("_copy_id").cast("string")),
        salt=101,
    )
    fare_z = _normal_from_hash(
        F.concat_ws("::", F.lit(seed), F.col("_row_key"), F.col("_copy_id").cast("string")),
        salt=202,
    )

    age_noise = age_z * F.lit(float(syn.noise_age_std))
    fare_noise = F.lit(1.0) + (fare_z * F.lit(float(syn.noise_fare_ratio)))

    return (
        expanded.withColumn(
            "Age",
            F.when(
                F.col("Age").isNotNull(),
                F.greatest(F.lit(0.5), F.col("Age") + age_noise),
            ).otherwise(F.col("Age")),
        )
        .withColumn(
            "Fare",
            F.when(
                F.col("Fare").isNotNull(),
                F.greatest(F.lit(0.0), F.col("Fare") * fare_noise),
            ).otherwise(F.col("Fare")),
        )
        .drop("_copy_id", "_row_key")
    )
