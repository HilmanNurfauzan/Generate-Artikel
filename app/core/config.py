import os
from dotenv import load_dotenv

# Load file .env di root project
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Error: SUPABASE_URL atau SUPABASE_KEY belum diatur di file .env!")

if not GROQ_API_KEY:
    raise ValueError("Error: GROQ_API_KEY belum diatur di file .env!")
