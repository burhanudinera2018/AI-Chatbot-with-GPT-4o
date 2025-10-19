# model.py
import os
from dotenv import load_dotenv

# --- Load environment variables ---
load_dotenv()

# --- Import LLM dari modul yang sesuai ---
# ChatOpenAI sekarang dipindahkan ke langchain_openai
from langchain_openai import ChatOpenAI # type: ignore

# (Opsional) kalau kamu nanti pakai embeddings atau tools lain, import dari langchain_community
# from langchain_community.embeddings import OpenAIEmbeddings
# from langchain_community.vectorstores import Chroma

# --- Fungsi untuk mendapatkan LLM instance ---
def get_llm(model_name="gpt-3.5-turbo", temperature=0.7):
    """
    Membuat instance LLM ChatOpenAI dengan konfigurasi API Key dari environment.
    """
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY belum diset di file .env")

    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=openai_api_key
    )
    return llm
