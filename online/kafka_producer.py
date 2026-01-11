import pandas as pd
from kafka import KafkaProducer
import json
import time

df = pd.read_csv("data/online.csv")

producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

for _, row in df.iterrows():
    row_dict = row.to_dict()
    row_dict.pop("Diabetes_binary", None)
    producer.send("health_data", value=row_dict)
    time.sleep(0.01)

producer.flush()
print("All data is sent to Kafka topic 'health_data'.")

