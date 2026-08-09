import sys

from dotenv import load_dotenv
from openai import OpenAI

from pathlib import Path

from sqlitesearch import VectorSearchIndex
from minsearch import VectorSearch, Index

import os

from rag import RAGWithMetrics
#from db_save import save_conversation

BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUT_DIR = BASE_DIR / "data" / "output"
DOC_NAME = "Ley_N_29733"

db_name = OUT_DIR / f"{DOC_NAME}_vectors.db"

def create_assistant():
    load_dotenv()

    vector_index = VectorSearchIndex(
            keyword_fields=["type"],
            mode="ivf",
            db_path=db_name
    )

    text_index = Index(
        text_fields=['content'],
        keyword_fields=['type']
    )

    token = os.getenv("GEMINI_API_KEY")
    endpoint = "https://generativelanguage.googleapis.com/v1beta/openai/"

    openai_client = OpenAI(
        base_url=endpoint,
        api_key=token,
    )

    return RAGWithMetrics(
        text_index,
        vector_index,
        llm_client=openai_client,
    )

if __name__ == "__main__":
    assistant = create_assistant()

    query = "¿Cual es el alcance de la ley 29733?"
    if len(sys.argv) > 1:
        query = sys.argv[1]

    answer = assistant.rag(query, eval_relevance=False)
    print(answer)

    #save_conversation(assistant.last_call, query, "llm-zoomcamp")