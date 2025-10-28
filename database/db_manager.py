import sqlite3
import bcrypt
import os
from datetime import datetime
from utils.encryption import encryptor
from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv('DATABASE_PATH', 'database/surgerisk.db')

class DatabaseManager:
    def __init__(self):
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self.init_tables()
    
    def init_tables(self):
        # Users table
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Patient profiles table (encrypted medical data)
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS patient_profiles (
                profile_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                age TEXT,
                gender TEXT,
                blood_type TEXT,
                medical_condition TEXT,
                hospital TEXT,
                admission_type TEXT,
                procedure TEXT,
                treatments TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        ''')
        
        # Predictions table
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                predicted_outcome TEXT NOT NULL,
                confidence_score REAL,
                recovery_days INTEGER,
                input_data TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        ''')
        
        # Chat history table
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS chat_history (
                chat_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                user_message TEXT NOT NULL,
                bot_response TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        ''')
        
        # Medical images analysis table
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS medical_images (
                image_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                image_type TEXT,
                analysis_result TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        ''')
        
        self.conn.commit()
    
    # User Management
    def register_user(self, username, password, email):
        try:
            password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt())
            self.cursor.execute(
                'INSERT INTO users (username, password_hash, email) VALUES (?, ?, ?)',
                (username, password_hash, email)
            )
            self.conn.commit()
            return True, "Registration successful"
        except sqlite3.IntegrityError:
            return False, "Username or email already exists"
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def authenticate_user(self, username, password):
        self.cursor.execute('SELECT user_id, password_hash FROM users WHERE username = ?', (username,))
        result = self.cursor.fetchone()
        if result and bcrypt.checkpw(password.encode(), result[1]):
            return True, result[0]
        return False, None
    
    # Patient Profile Management
    def save_patient_profile(self, user_id, patient_data):
        try:
            encrypted_data = {
                'age': encryptor.encrypt(str(patient_data.get('age', ''))),
                'gender': encryptor.encrypt(patient_data.get('gender', '')),
                'blood_type': encryptor.encrypt(patient_data.get('blood_type', '')),
                'medical_condition': encryptor.encrypt(patient_data.get('medical_condition', '')),
                'hospital': encryptor.encrypt(patient_data.get('hospital', '')),
                'admission_type': encryptor.encrypt(patient_data.get('admission_type', '')),
                'procedure': encryptor.encrypt(patient_data.get('procedure', '')),
                'treatments': encryptor.encrypt(patient_data.get('treatments', ''))
            }
            
            self.cursor.execute('''
                INSERT INTO patient_profiles 
                (user_id, age, gender, blood_type, medical_condition, hospital, admission_type, procedure, treatments)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (user_id, encrypted_data['age'], encrypted_data['gender'], encrypted_data['blood_type'],
                  encrypted_data['medical_condition'], encrypted_data['hospital'], encrypted_data['admission_type'],
                  encrypted_data['procedure'], encrypted_data['treatments']))
            
            self.conn.commit()
            return True, "Profile saved successfully"
        except Exception as e:
            return False, f"Error saving profile: {str(e)}"
    
    def get_patient_profile(self, user_id):
        self.cursor.execute('SELECT * FROM patient_profiles WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1', (user_id,))
        result = self.cursor.fetchone()
        if result:
            return {
                'age': encryptor.decrypt(result[2]),
                'gender': encryptor.decrypt(result[3]),
                'blood_type': encryptor.decrypt(result[4]),
                'medical_condition': encryptor.decrypt(result[5]),
                'hospital': encryptor.decrypt(result[6]),
                'admission_type': encryptor.decrypt(result[7]),
                'procedure': encryptor.decrypt(result[8]),
                'treatments': encryptor.decrypt(result[9])
            }
        return None
    
    # Prediction Management
    def save_prediction(self, user_id, outcome, confidence, recovery_days, input_data):
        try:
            self.cursor.execute('''
                INSERT INTO predictions (user_id, predicted_outcome, confidence_score, recovery_days, input_data)
                VALUES (?, ?, ?, ?, ?)
            ''', (user_id, outcome, confidence, recovery_days, str(input_data)))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"Error saving prediction: {e}")
            return False
    
    def get_user_predictions(self, user_id, limit=10):
        self.cursor.execute('''
            SELECT predicted_outcome, confidence_score, recovery_days, created_at 
            FROM predictions WHERE user_id = ? 
            ORDER BY created_at DESC LIMIT ?
        ''', (user_id, limit))
        return self.cursor.fetchall()
    
    # Chat History Management
    def save_chat(self, user_id, user_message, bot_response):
        try:
            self.cursor.execute('''
                INSERT INTO chat_history (user_id, user_message, bot_response)
                VALUES (?, ?, ?)
            ''', (user_id, user_message, bot_response))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"Error saving chat: {e}")
            return False
    
    def get_chat_history(self, user_id, limit=50):
        self.cursor.execute('''
            SELECT user_message, bot_response, created_at 
            FROM chat_history WHERE user_id = ? 
            ORDER BY created_at ASC LIMIT ?
        ''', (user_id, limit))
        return self.cursor.fetchall()
    
    # Medical Image Analysis
    def save_image_analysis(self, user_id, image_type, analysis_result):
        try:
            self.cursor.execute('''
                INSERT INTO medical_images (user_id, image_type, analysis_result)
                VALUES (?, ?, ?)
            ''', (user_id, image_type, analysis_result))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"Error saving image analysis: {e}")
            return False
    
    def close(self):
        self.conn.close()

# Initialize database manager
db = DatabaseManager()