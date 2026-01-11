from pyspark.ml.feature import VectorAssembler

def preprocess(df):
    feature_cols = [c for c in df.columns if c != "Diabetes_binary"]

    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features"
    )

    df = assembler.transform(df)
    df = df.withColumnRenamed("Diabetes_binary", "label")

    return df.select("features", "label")
