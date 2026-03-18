import psycopg2
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

DB_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/voice_db"
)

MIGRATIONS_DIR = Path("Backend/database/migrations")


def init_db():
    conn = psycopg2.connect(DB_URL)
    cursor = conn.cursor()

    try:
        # Get all .sql files sorted by name
        migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))

        if not migration_files:
            print("No migration files found.")
            return

        for migration_file in migration_files:
            print(f"Applying migration: {migration_file.name}")

            with open(migration_file, "r", encoding="utf-8") as f:
                sql_script = f.read()

            cursor.execute(sql_script)
            conn.commit()

        print("All migrations applied successfully.")

    except psycopg2.Error as e:
        conn.rollback()
        print(f"Migration error: {e}")

    finally:
        conn.close()


if __name__ == "__main__":
    init_db()