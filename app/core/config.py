import os
from dotenv import load_dotenv

# Load file .env di root project
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "z-ai/glm-5.2")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral/mistral-large-latest")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Error: SUPABASE_URL atau SUPABASE_KEY belum diatur di file .env!")

if not MISTRAL_API_KEY and not NVIDIA_API_KEY and not GROQ_API_KEY:
    raise ValueError("Error: MISTRAL_API_KEY, NVIDIA_API_KEY, atau GROQ_API_KEY belum diatur di file .env!")
