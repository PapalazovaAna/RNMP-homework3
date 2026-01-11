import os
import subprocess
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from preprocessing import preprocess
from pyspark.sql import SparkSession


HADOOP_HOME = r"C:\hadoop"
os.environ["HADOOP_HOME"] = HADOOP_HOME
os.environ["PATH"] = os.path.join(HADOOP_HOME, "bin") + ";" + os.environ.get("PATH", "")


print("HADOOP_HOME:", os.environ.get("HADOOP_HOME"))
print("PATH:", os.environ.get("PATH"))

try:
    subprocess.run(["winutils.exe", "ls", "C:\\"], check=True)
except Exception as e:
    print("Can't call winutils.exe:", e)


spark = SparkSession.builder \
    .appName("OfflineTraining") \
    .master("local[*]") \
    .getOrCreate()


df = spark.read.csv("../data/offline.csv", header=True, inferSchema=True)
df = preprocess(df)

train, test = df.randomSplit([0.8, 0.2], seed=42)

models = [
    LogisticRegression(maxIter=10),
    LogisticRegression(maxIter=50, regParam=0.01),
    RandomForestClassifier(numTrees=50)
]

evaluator = MulticlassClassificationEvaluator(metricName="f1")

best_f1 = 0
best_model = None

for model in models:
    m = model.fit(train)
    preds = m.transform(test)
    f1 = evaluator.evaluate(preds)
    print(model, "F1 =", f1)

    if f1 > best_f1:
        best_f1 = f1
        best_model = m


output_path = "offline/saved_model"

if not os.path.exists("offline"):
    os.makedirs("offline")

best_model.write().overwrite().save(output_path)
print("The model is saved in:", output_path)

spark.stop()
