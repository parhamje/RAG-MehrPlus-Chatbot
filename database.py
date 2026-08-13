import sqlite3
import os
from datetime import datetime
import jdatetime

DB_PATH = "./.data/chats.db"

def init_db():
    """Initialize the SQLite database and create tables if they don't exist."""
    if not os.path.exists("./.data"):
        os.makedirs("./.data")
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS chats (
            id TEXT PRIMARY KEY,
            query TEXT,
            response TEXT,
            feedback TEXT DEFAULT 'none',
            timestamp TEXT
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS files (
            filename TEXT PRIMARY KEY,
            status TEXT DEFAULT 'New',
            last_updated TEXT,
            error_message TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

def add_chat_record(msg_id, query, response):
    """Insert a new chat record."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    
    cursor.execute('''
        INSERT INTO chats (id, query, response, feedback, timestamp)
        VALUES (?, ?, ?, ?, ?)
    ''', (msg_id, query, response, 'none', timestamp))
    
    conn.commit()
    conn.close()

def update_feedback(msg_id, rating):
    """Update feedback for a specific chat."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    feedback_val = "up" if rating == "like" else "down"
    
    cursor.execute('''
        UPDATE chats SET feedback = ? WHERE id = ?
    ''', (feedback_val, msg_id))
    
    conn.commit()
    conn.close()

def get_all_chats():
    """Retrieve all chats sorted by timestamp descending."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # To return dict-like objects
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM chats ORDER BY timestamp DESC LIMIT 100')
    rows = cursor.fetchall()
    
    chats = []
    for row in rows:
        # Convert timestamp to Persian
        persian_time = row["timestamp"]
        try:
            if row["timestamp"]:
                dt = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M")
                jalali_dt = jdatetime.datetime.fromgregorian(datetime=dt)
                persian_time = jalali_dt.strftime("%Y/%m/%d %H:%M")
        except Exception:
            pass

        chats.append({
            "id": row["id"],
            "query": row["query"],
            "response": row["response"],
            "feedback": row["feedback"],
            "time": persian_time
        })
    
    conn.close()
    return chats

def delete_chat_record(msg_id):
    """Delete a specific chat record."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('DELETE FROM chats WHERE id = ?', (msg_id,))
    
    conn.commit()
    conn.close()

def get_dashboard_stats():
    """
    Get statistics for the dashboard:
    1. Daily request counts for the last 7 days.
    2. Feedback summary (up, down, none).
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # 1. Daily Requests (Last 7 Days)
    # We grab the date part (YYYY-MM-DD) from timestamp column
    cursor.execute('''
        SELECT substr(timestamp, 1, 10) as date, COUNT(*) as count
        FROM chats
        GROUP BY date
        ORDER BY date DESC
        LIMIT 7
    ''')
    daily_rows = cursor.fetchall()
    
    daily_stats = {row[0]: row[1] for row in daily_rows}

    # 2. Feedback Stats
    cursor.execute('''
        SELECT feedback, COUNT(*) as count
        FROM chats
        GROUP BY feedback
    ''')
    feedback_rows = cursor.fetchall()
    
    feedback_stats = {"up": 0, "down": 0, "none": 0}
    for row in feedback_rows:
        key = row[0] if row[0] in feedback_stats else "none"
        feedback_stats[key] = row[1]

    conn.close()
    
    return {
        "daily_requests": daily_stats,
        "feedback_summary": feedback_stats
    }

def update_file_status(filename, status, error_message=None):
    """Update or insert file status."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    cursor.execute('''
        INSERT INTO files (filename, status, last_updated, error_message)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(filename) DO UPDATE SET
            status=excluded.status,
            last_updated=excluded.last_updated,
            error_message=excluded.error_message
    ''', (filename, status, timestamp, error_message))
    
    conn.commit()
    conn.close()

def get_file_status(filename):
    """Get status for a specific file."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('SELECT status, error_message FROM files WHERE filename = ?', (filename,))
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return {"status": row[0], "error": row[1]}
    return None

def delete_file_record(filename):
    """Delete a file record from the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('DELETE FROM files WHERE filename = ?', (filename,))
    
    conn.commit()
    conn.close()
