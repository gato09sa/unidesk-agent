"""Build the Chroma vector store from the official Yachay Tech PDFs (R12: RAG, R6: vector memory).

Run once:  python -m src.ingest
"""
import re
import shutil

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHROMA_DIR, COLLECTION, RAW_DIR, get_embeddings

# Human-readable titles used in citations
TITLES = {
    "estatuto_uitey.pdf": "Estatuto UITEY",
    "reglamento_matriculas_aranceles.pdf": "Reglamento de matrículas y aranceles de posgrado",
    "reglamento_regimen_academico_ces_2023.pdf": "Reglamento de Régimen Académico (CES, codificación 2023)",
    "reglamento_becas_2023.pdf": "Reglamento de becas y ayudas económicas",
    "reglamento_nivelacion_admision.pdf": "Reglamento de nivelación y admisión",
    "reglamento_residencias.pdf": "Reglamento de residencias",
    "instructivo_integracion_curricular.pdf": "Instructivo de trabajo de integración curricular",
}


def load_documents():
    docs = []
    for pdf in sorted(RAW_DIR.glob("*.pdf")):
        if pdf.name.startswith("calendario"):
            continue  # the calendar is served by a tool from a clean CSV, not by RAG
        for page in PyPDFLoader(str(pdf)).load():
            page.page_content = re.sub(r"\s+", " ", page.page_content).strip()
            if len(page.page_content) < 50:
                continue
            page.metadata = {
                "source": pdf.name,
                "title": TITLES.get(pdf.name, pdf.stem),
                "page": page.metadata.get("page", 0) + 1,  # 1-based for humans
            }
            docs.append(page)
    return docs


def main():
    docs = load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"{len(docs)} pages -> {len(chunks)} chunks. Embedding (this takes a few minutes on CPU)...")

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    Chroma.from_documents(
        chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION,
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"Vector store saved in {CHROMA_DIR}")


if __name__ == "__main__":
    main()
