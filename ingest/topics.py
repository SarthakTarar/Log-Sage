"""Create the Kafka topics (idempotent): `python -m ingest.topics`."""

from ingest.kafka_io import TOPICS, create_topics

if __name__ == "__main__":
    for name, status in create_topics().items():
        print(f"{name:15} partitions={TOPICS[name]}  {status}")
