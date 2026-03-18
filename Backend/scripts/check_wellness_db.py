import os
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv()

def check_insights():
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        print("Error: DATABASE_URL not found in environment.")
        return

    try:
        # Connect to DB
        conn = psycopg2.connect(db_url)
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        # Query last 3 entries
        print("\n--- Checking Latest Wellness Insights ---")
        cur.execute("""
            SELECT id, insight_type, description, generated_at 
            FROM wellness_insights 
            ORDER BY generated_at DESC 
            LIMIT 3
        """)
        
        rows = cur.fetchall()
        
        if not rows:
            print("No insights found in the database.")
        else:
            for row in rows:
                print(f"\n[ID: {row['id']}] | [Type: {row['insight_type']}] | [Date: {row['generated_at']}]")
                print(f"Description: {row['description']}")
                print("-" * 50)
                
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Database Error: {e}")

if __name__ == "__main__":
    check_insights()
