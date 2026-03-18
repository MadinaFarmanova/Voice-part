import os
import sys

from dotenv import load_dotenv
from redis import Redis
from rq import Queue
from rq.worker import SimpleWorker
from rq.timeouts import BaseDeathPenalty


class NoOpDeathPenalty(BaseDeathPenalty):
    """
    Windows-safe death penalty that does NOT use signals (SIGALRM).
    It effectively disables job timeouts but prevents crashes on Windows.
    """

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Do not swallow exceptions from the job itself.
        return False


# Ensure project root is on sys.path so the worker can import
# modules like "Backend.jobs.worker_tasks" when executing jobs.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


load_dotenv()


def main() -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    conn = Redis.from_url(redis_url)

    # IMPORTANT: disable timeout here
    q = Queue("voice", connection=conn, default_timeout=None)

    worker = SimpleWorker([q], connection=conn)

    # On Windows, RQ's default death penalty uses SIGALRM, which doesn't exist.
    # Override it with a no-op implementation so jobs don't immediately fail.
    if os.name == "nt":
        worker.death_penalty_class = NoOpDeathPenalty

    worker.work(with_scheduler=False)


if __name__ == "__main__":
    main()