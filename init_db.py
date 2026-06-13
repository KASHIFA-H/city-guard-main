import sqlite3
from werkzeug.security import generate_password_hash
import os

DATABASE = 'database.db'

def init_db():
    if os.path.exists(DATABASE):
        os.remove(DATABASE) # Start fresh for initialization

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    # Create Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fullname TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('public', 'admin'))
        )
    ''')

    # Create Complaints table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            complaint_type TEXT NOT NULL,
            location TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            description TEXT NOT NULL,
            image_path TEXT,
            status TEXT DEFAULT 'Submitted' CHECK(status IN ('Submitted', 'Under Review', 'In Progress', 'Resolved', 'Closed')),
            priority TEXT DEFAULT 'None' CHECK(priority IN ('None', 'Low', 'Medium', 'High')),
            remarks TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES Users (id)
        )
    ''')

    # Create Predictions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_type TEXT NOT NULL,
            probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Insert default admin user
    hashed_password = generate_password_hash('admin123')
    cursor.execute('''
        INSERT INTO Users (fullname, email, password, role)
        VALUES (?, ?, ?, ?)
    ''', ('Government Admin', 'admin@gov.in', hashed_password, 'admin'))

    conn.commit()
    conn.close()
    print("Database initialized successfully with default admin account (admin@gov.in / admin123).")

if __name__ == '__main__':
    init_db()
