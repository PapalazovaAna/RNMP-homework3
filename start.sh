#!/bin/sh
py -m venv ./venv
py -3 -m pip install -r requirements.txt
docker-compose up -d
py online/kafka-producer.py
