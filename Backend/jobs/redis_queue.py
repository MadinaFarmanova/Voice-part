import os
from dotenv import load_dotenv
from redis import Redis
from rq import Queue

load_dotenv()

def get_redis():
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    return Redis.from_url(redis_url)

def get_queue(name: str = "voice"):
    return Queue(name, connection=get_redis())