"""
Generate encryption key for secure medical data storage
Run this once and add the key to your .env file
"""

from cryptography.fernet import Fernet

def generate_key():
    key = Fernet.generate_key()
    print("=" * 60)
    print("🔐 ENCRYPTION KEY GENERATED")
    print("=" * 60)
    print("\nAdd this to your .env file:")
    print(f"ENCRYPTION_KEY={key.decode()}")
    print("\n⚠️  IMPORTANT: Keep this key secure and never share it!")
    print("=" * 60)

if __name__ == "__main__":
    generate_key()