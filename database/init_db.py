"""
Database initialization script
Run this once to create all necessary tables
"""

from database.db_manager import db

def initialize_database():
    print("Initializing Surgerisk database...")
    
    # Tables are automatically created by DatabaseManager.__init__()
    # This script can be used for any additional setup or migrations
    
    print("✅ Database initialized successfully!")
    print(f"Database location: {db.conn}")
    
    # Verify tables
    db.cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = db.cursor.fetchall()
    
    print("\n📊 Created tables:")
    for table in tables:
        print(f"  - {table[0]}")
    
    db.close()

if __name__ == "__main__":
    initialize_database()