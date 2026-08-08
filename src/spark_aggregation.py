"""
Big-data layer: distributed loading, cleaning, and aggregation of security logs
using PySpark. Demonstrates the kind of processing Hadoop/Spark would do on real
firewall/server/network logs at scale.

Run:
    python3 src/spark_aggregation.py
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType

from columns import COLUMN_NAMES, ATTACK_CATEGORY_MAP, CATEGORIES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_RAW = os.path.join(DATA_DIR, "KDDTrain+.txt")
TEST_RAW = os.path.join(DATA_DIR, "KDDTest+.txt")
TRAIN_CLEAN = os.path.join(DATA_DIR, "train_clean.csv")
TEST_CLEAN = os.path.join(DATA_DIR, "test_clean.csv")


def build_schema():
    fields = []
    for name in COLUMN_NAMES:
        if name in ("protocol_type", "service", "flag", "label"):
            fields.append(StructField(name, StringType(), True))
        elif name == "difficulty":
            fields.append(StructField(name, IntegerType(), True))
        else:
            fields.append(StructField(name, DoubleType(), True))
    return StructType(fields)


def load_and_label(spark, path):
    df = spark.read.csv(path, schema=build_schema(), header=False)

    # Map fine-grained attack labels (e.g. "neptune", "smurf") down to 5 standard
    # categories used across the intrusion-detection literature: normal/DoS/Probe/R2L/U2R
    mapping_expr = F.create_map([F.lit(x) for pair in ATTACK_CATEGORY_MAP.items() for x in pair])
    df = df.withColumn("attack_category", mapping_expr[F.col("label")])
    df = df.withColumn("attack_category", F.coalesce(F.col("attack_category"), F.lit("normal")))
    df = df.withColumn("is_attack", (F.col("attack_category") != "normal").cast(IntegerType()))
    return df


def print_distributed_summary(df, name):
    print(f"\n=== {name}: record count ===")
    print(df.count())

    print(f"\n=== {name}: traffic by attack category (Spark groupBy/agg) ===")
    df.groupBy("attack_category").count().orderBy(F.desc("count")).show(truncate=False)

    print(f"\n=== {name}: traffic by protocol ===")
    df.groupBy("protocol_type").count().orderBy(F.desc("count")).show(truncate=False)

    print(f"\n=== {name}: top 10 services by attack volume ===")
    (
        df.filter(F.col("is_attack") == 1)
        .groupBy("service")
        .count()
        .orderBy(F.desc("count"))
        .show(10, truncate=False)
    )

    print(f"\n=== {name}: average connection stats by attack category ===")
    (
        df.groupBy("attack_category")
        .agg(
            F.avg("duration").alias("avg_duration"),
            F.avg("src_bytes").alias("avg_src_bytes"),
            F.avg("dst_bytes").alias("avg_dst_bytes"),
            F.avg("count").alias("avg_conn_count"),
        )
        .orderBy("attack_category")
        .show(truncate=False)
    )


def main():
    spark = (
        SparkSession.builder.appName("CyberShieldAnalytics-LogAggregation")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    train_df = load_and_label(spark, TRAIN_RAW)
    test_df = load_and_label(spark, TEST_RAW)

    print_distributed_summary(train_df, "TRAIN")
    print_distributed_summary(test_df, "TEST")

    # Write cleaned, labeled data back out as single CSV files for the ML stage.
    # coalesce(1) forces a single output file since this is a small demo dataset;
    # on a real cluster you would keep it partitioned.
    (
        train_df.coalesce(1)
        .write.mode("overwrite")
        .option("header", True)
        .csv(TRAIN_CLEAN + "_dir")
    )
    (
        test_df.coalesce(1)
        .write.mode("overwrite")
        .option("header", True)
        .csv(TEST_CLEAN + "_dir")
    )

    # Move the single part file to a clean, predictable filename.
    for out_dir, final_path in [(TRAIN_CLEAN + "_dir", TRAIN_CLEAN), (TEST_CLEAN + "_dir", TEST_CLEAN)]:
        part_file = [f for f in os.listdir(out_dir) if f.startswith("part-") and f.endswith(".csv")][0]
        os.replace(os.path.join(out_dir, part_file), final_path)

    print(f"\nCleaned train data written to: {TRAIN_CLEAN}")
    print(f"Cleaned test data written to:  {TEST_CLEAN}")

    spark.stop()


if __name__ == "__main__":
    main()
