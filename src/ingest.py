import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from urllib.parse import urlparse
from IPython import embed
import requests

from pypdf import PdfReader
from gitsource import chunk_documents
from sqlitesearch import VectorSearchIndex

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embed.embedder import Embedder

BASE_DIR = Path.cwd()
RAW_DIR = BASE_DIR / "data" / "input"
OUT_DIR = BASE_DIR / "data" / "output"

BASE_URL = "https://cdn.www.gob.pe/uploads/document/file/272360/Ley%20N%C2%BA%2029733.pdf.pdf?v=1618338779"
DOC_NAME = "Ley_N_29733"

RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

def download_sources():

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    with requests.Session() as session:
        session.headers.update(headers)

        url = BASE_URL
        doc_name = DOC_NAME

        if not url:
            exit("No URL provided for download.")

        print(f"Downloading: {doc_name}...")
        try:
            response = session.get(url, timeout=30.0)
            response.raise_for_status()

            content_type = response.headers.get("content-type", "").lower()

            clean_url_path = urlparse(url).path.lower()

            is_pdf_bytes = response.content.startswith(b"%PDF")

            if (
                "pdf" in content_type
                or "octet-stream" in content_type
                or clean_url_path.endswith(".pdf")
                or is_pdf_bytes
            ):
                ext = ".pdf"
            else:
                ext = ".html"

            file_path = RAW_DIR / f"{doc_name}{ext}"
            file_path.write_bytes(response.content)
            print(f"  --> Saved as {ext}: {file_path.name}")

        except requests.RequestException as e:
            print(f"  ❌ Failed to download {url}: {e}")

def pdf_to_json():
    pdf_path = RAW_DIR / f"{DOC_NAME}.pdf"
    json_path = OUT_DIR / f"{DOC_NAME}_preprocessed.json"

    if not pdf_path.exists():
        print(f"PDF file not found: {pdf_path}")
        return

    reader = PdfReader(pdf_path)
    documents_data = []

    for page_idx, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text or page_idx in [0,1, 12, 13]:
            continue

        lines = [line.strip() for line in text.split("\n") if line.strip()]

        if len(lines) >= 3:

            page_val = int(lines[0]) if lines[0].isdigit() else (page_idx + 1)
            
            third_line = lines[2]
            doc_type = "Reglamento" if "Reglamento" in third_line else "Ley"
            
            remaining_lines = lines[4:]
            
            content_val = "\n".join(remaining_lines)
            
            # Construir el objeto de la página
            page_obj = {
                "page": page_val,
                "type": doc_type,
                "content": content_val
            }
            
            documents_data.append(page_obj)

    with open(json_path, "w", encoding="utf-8") as json_file:
        json.dump(documents_data, json_file, ensure_ascii=False, indent=4)

    print(f"Converted PDF to JSON: {json_path.name}")

def chunking():
    json_path = OUT_DIR / f"{DOC_NAME}_preprocessed.json"
    chunked_json_path = OUT_DIR / f"{DOC_NAME}_chunked.json"

    if not json_path.exists():
        print(f"Preprocessed JSON file not found: {json_path}")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        pages_data = json.load(f)

    OVERLAP_CHARS = 350
    documents_to_split = []

    for i, p in enumerate(pages_data):
        current_content = p["content"]

        if i > 0 and pages_data[i-1]["type"] == p["type"]:
            previous_tail = pages_data[i-1]["content"][-OVERLAP_CHARS:]
            extended_content = f"...{previous_tail}\n\n{current_content}"
        else:
            extended_content = current_content

        # Convertimos a objeto Document de LangChain conservando metadata
        documents_to_split.append(
            Document(
                page_content=extended_content,
                metadata={
                    "page": p["page"],
                    "type": p["type"]
                }
            )
        )

    # 2. Configurar el RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=500,
        add_start_index=True,
        separators=[
            "\n\nArtículo ", 
            "\n\nDISPOSICIÓN ", 
            "\n\nCAPÍTULO ", 
            "\n\nTÍTULO ", 
            "\n\n", 
            "\n", 
            " ", 
            ""
        ]
    )

    # 3. Ejecutar el chunking manteniendo la metadata
    split_docs = text_splitter.split_documents(documents_to_split)

    # 4. Formatear la salida a lista de diccionarios para exportar a JSON
    chunked_documents = [
        {
            "start": doc.metadata["start_index"],
            "content": doc.page_content,
            "page": doc.metadata["page"],
            "type": doc.metadata["type"]
        }
        for doc in split_docs
    ]

    print(f"Processed pages: {len(pages_data)}")
    print(f"Chunks created: {len(chunked_documents)}")

    with open(chunked_json_path, "w", encoding="utf-8") as chunked_json_file:
        json.dump(chunked_documents, chunked_json_file, ensure_ascii=False, indent=4)

    print(f"Chunked documents saved to: {chunked_json_path.name}")

    return chunked_documents

def index_vector_db(chunks):

    embed = Embedder()

    db_name = OUT_DIR / f"{DOC_NAME}_vectors.db"

    vs_index = VectorSearchIndex(
        keyword_fields=["type"],
        mode="ivf",
        db_path=db_name
    )

    try:

        chunks_content = [chunk["content"] for chunk in chunks]

        X = embed.encode_batch(chunks_content)

        vs_index.fit(X, chunks)

        print(f"Vector database indexed and saved to: {db_name.name}")

    except Exception as e:
        print(f"Error during vector database indexing: {e}")
        vs_index.close()

    vs_index.close()


if __name__ == "__main__":
    print("Starting download of sources...")
    download_sources()
    print("Converting PDF to JSON...")
    pdf_to_json()
    print("Chunking documents...")
    chunked_documents = chunking()
    print("Indexing vector database...")
    index_vector_db(chunked_documents)