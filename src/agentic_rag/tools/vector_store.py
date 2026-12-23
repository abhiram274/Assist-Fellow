"""ChromaDB vector store tool for searching local markdown/text documents."""

from pathlib import Path
import chromadb
from agentic_rag.config import settings
from agentic_rag.schemas import EvidenceItem

COLLECTION_NAME = "novacloud_docs"


def _chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """Split text into overlapping character chunks."""
    chunks: list[str] = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _get_collection() -> chromadb.Collection:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def index_documents(docs_dir: Path | None = None) -> int:
    """Index all .md and .txt files from docs_dir into ChromaDB."""
    target_dir = docs_dir or settings.docs_dir
    if not target_dir.exists():
        return 0

    collection = _get_collection()
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str]] = []

    for file_path in sorted(target_dir.glob("*")):
        if file_path.suffix.lower() not in {".md", ".txt"}:
            continue
        content = file_path.read_text(encoding="utf-8")
        for idx, chunk in enumerate(_chunk_text(content)):
            ids.append(f"{file_path.name}::chunk_{idx}")
            documents.append(chunk)
            metadatas.append({"source": file_path.name, "chunk": str(idx)})

    if documents:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(documents)


def search_documents(
    query: str, sub_question_id: str = "sq_1", top_k: int = 3
) -> list[EvidenceItem]:
    """Search indexed documents in ChromaDB and return EvidenceItem list."""
    collection = _get_collection()
    if collection.count() == 0:
        index_documents()

    if collection.count() == 0:
        return []

    results = collection.query(query_texts=[query], n_results=min(top_k, collection.count()))
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    items: list[EvidenceItem] = []
    for doc, meta, dist in zip(docs, metas, distances):
        filename = meta.get("source", "unknown_doc") if meta else "unknown_doc"
        chunk_idx = meta.get("chunk", "0") if meta else "0"
        items.append(
            EvidenceItem(
                sub_question_id=sub_question_id,
                source="vector_db",
                query_used=query,
                content=doc,
                citation=f"{filename} (chunk {chunk_idx})",
                metadata={"distance": round(float(dist), 4)},
            )
        )
    return items
