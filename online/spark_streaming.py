import sys
import os
import subprocess

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from offline.preprocessing import preprocess

from pyspark.sql.functions import from_json, col
from pyspark.sql.types import *
from pyspark.ml.classification import LogisticRegressionModel, RandomForestClassificationModel
from pyspark.sql import SparkSession


HADOOP_HOME = r"C:\hadoop"
os.environ["HADOOP_HOME"] = HADOOP_HOME
os.environ["PATH"] = os.path.join(HADOOP_HOME, "bin") + ";" + os.environ.get("PATH", "")


print("HADOOP_HOME:", os.environ.get("HADOOP_HOME"))
print("PATH:", os.environ.get("PATH"))

try:
    subprocess.run(["winutils.exe", "ls", "C:\\"], check=True)
except Exception as e:
    print("I can't call winutils.exe:", e)


spark = SparkSession.builder \
    .appName("StreamingPrediction") \
    .getOrCreate()

schema = StructType([
    StructField(c, DoubleType()) for c in [
        "HighBP","HighChol","CholCheck","BMI","Smoker",
        "Stroke","HeartDiseaseorAttack","PhysActivity",
        "Fruits","Veggies","HvyAlcoholConsump",
        "AnyHealthcare","NoDocbcCost","GenHlth",
        "MentHlth","PhysHlth","DiffWalk","Sex",
        "Age","Education","Income"
    ]
])

df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "health_data") \
    .load()

df = df.select(from_json(col("value").cast("string"), schema).alias("data")).select("data.*")

model = LogisticRegressionModel.load("offline/offline/saved_model")

feature_cols = [
    "HighBP","HighChol","CholCheck","BMI","Smoker",
    "Stroke","HeartDiseaseorAttack","PhysActivity",
    "Fruits","Veggies","HvyAlcoholConsump",
    "AnyHealthcare","NoDocbcCost","GenHlth",
    "MentHlth","PhysHlth","DiffWalk","Sex",
    "Age","Education","Income"
]

from pyspark.ml.feature import VectorAssembler

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
df_for_prediction = assembler.transform(df)

preds = model.transform(df_for_prediction)

output = preds.select(
    col("prediction").cast("string").alias("value")
)

query = output.writeStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("topic", "health_data_predicted") \
    .option("checkpointLocation", "/tmp/checkpoint") \
    .start()


query.awaitTermination()
