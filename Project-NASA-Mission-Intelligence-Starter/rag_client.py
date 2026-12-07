import chromadb
from chromadb.config import Settings
from typing import Dict, List, Optional
from pathlib import Path
import os
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction


EMBEDDING_MODEL = "text-embedding-3-small"
# OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://openai.vocareum.com/v1")
OPENAI_BASE_URL = "https://openai.vocareum.com/v1" #Since this is done with Vocareum gate, no other link is provided

def _embedding_function() -> OpenAIEmbeddingFunction:
    api_key = (os.getenv("OPENAI_API_KEY_VOC") or "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY_VOC is not set")
    os.environ["CHROMA_OPENAI_API_KEY"] = api_key
    return OpenAIEmbeddingFunction(
        api_key_env_var="CHROMA_OPENAI_API_KEY",
        model_name=EMBEDDING_MODEL,
        api_base=OPENAI_BASE_URL,
    )

# Context truncation: to keep the prompt within specific budget when n_docs is large
MAX_DOC_CHARS = 1500

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path.cwd() #Current Working Directory
    # A Chroma folder is a directory whose name starts with "chroma"
    # (e.g. ./chroma_db_openai) and contains Chroma's sqlite file.
    
    """ TODOS
    # Look for ChromaDB directories
    # TODO: Create list of directories that match specific criteria (directory type and name pattern)

    # TODO: Loop through each discovered directory
        # TODO: Wrap connection attempt in try-except block for error handling
        
            # TODO: Initialize database client with directory path and configuration settings
            
            # TODO: Retrieve list of available collections from the database
            
            # TODO: Loop through each collection found
                # TODO: Create unique identifier key combining directory and collection names
                # TODO: Build information dictionary containing:
                    # TODO: Store directory path as string
                    # TODO: Store collection name
                    # TODO: Create user-friendly display name
                    # TODO: Get document count with fallback for unsupported operations
                # TODO: Add collection information to backends dictionary
        
        # TODO: Handle connection or access errors gracefully
            # TODO: Create fallback entry for inaccessible directories
            # TODO: Include error information in display name with truncation
            # TODO: Set appropriate fallback values for missing information

    # TODO: Return complete backends dictionary with all discovered collections
    """
    
    possible_directories =[
        path for path in current_dir.iterdir()
        if path.is_dir() and path.name.lower().startswith("chroma")
        and (path / "chroma.sqlite3").exists()
    ]

    for chroma_dir in possible_directories:
        try:
            client = chromadb.PersistentClient(
                path=str(chroma_dir),
                settings=Settings(anonymized_telemetry=False),
            )
            collections = client.list_collections()

            for col in collections:
                # Older Chroma versions return names, newer return Collection objects
                name = col if isinstance(col, str) else col.name
                key = f"{chroma_dir.name}::{name}"

                try:
                    count = client.get_collection(name).count()
                except Exception:
                    count = "unknown"  # e.g. API key not set yet

                backends[key] = {
                    "directory": str(chroma_dir),
                    "collection_name": name,
                    "display_name": f"{name} ({chroma_dir.name}, {count} docs)",
                    "document_count": count,
                }

        except Exception as e:
            # why a folder failed
            error_msg = str(e)
            if len(error_msg) > 50:
                error_msg = error_msg[:50] + "..."
            backends[f"{chroma_dir.name}::error"] = {
                "directory": str(chroma_dir),
                "collection_name": "unknown",
                "display_name": f"{chroma_dir.name} (error: {error_msg})",
                "document_count": 0,
            }

    return backends

def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""
    # Return of format: (Collection, Success, Error)
    """" TODOS
    # TODO: Create a chomadb persistentclient
    # TODO: Return the collection with the collection_name
    """
    try:
        client = chromadb.PersistentClient(
            path=chroma_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        collection = client.get_collection(
            name=collection_name,
            embedding_function=_embedding_function(),
        )
        return collection, True, None
    except Exception as e:
        return None, False, e

def retrieve_documents(collection, query: str, n_results: int = 3, 
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""
    """ TODOS
    # TODO: Initialize filter variable to None (represents no filtering)

    # TODO: Check if filter parameter exists and is not set to "all" or equivalent
    # TODO: If filter conditions are met, create filter dictionary with appropriate field-value pairs

    # TODO: Execute database query with the following parameters:
        # TODO: Pass search query in the required format
        # TODO: Set maximum number of results to return
        # TODO: Apply conditional filter (None for no filtering, dictionary for specific filtering)

    # TODO: Return query results to caller
    """

    where_filter = None
    if mission_filter and mission_filter.lower() not in ("all", "any", ""):
        where_filter = {"mission": mission_filter}

    results = collection.query(
        query_texts = [query],
        n_results = n_results,
        where = where_filter,
        include =["documents", "metadatas", "distances"]
    )

    # Sorting by score and dropping duplicate snippets (from neighbor chunks)
    # so the LLM never sees the same text twice.
    docs, metas, dists = results["documents"][0], results["metadatas"][0], results["distances"][0]
    seen, kept = set(), []
    for doc, meta, dist in sorted(zip(docs, metas, dists), key=lambda x: x[2]):
        key = " ".join(doc.split()).lower()   # normalize whitespace and case
        if key not in seen:
            seen.add(key)
            kept.append((doc, meta, dist))
    results["documents"][0] = [d for d, _, _ in kept]
    results["metadatas"][0] = [m for _, m, _ in kept]
    results["distances"][0] = [s for _, _, s in kept]
    return results
        
def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""

    """ TODOS
    # TODO: Initialize list with header text for context section

    # TODO: Loop through paired documents and their metadata using enumeration
        # TODO: Extract mission information from metadata with fallback value
        # TODO: Clean up mission name formatting (replace underscores, capitalize)
        # TODO: Extract source information from metadata with fallback value  
        # TODO: Extract category information from metadata with fallback value
        # TODO: Clean up category name formatting (replace underscores, capitalize)
        
        # TODO: Create formatted source header with index number and extracted information
        # TODO: Add source header to context parts list
        
        # TODO: Check document length and truncate if necessary
        # TODO: Add truncated or full document content to context parts list

    # TODO: Join all context parts with newlines and return formatted string
    """

    context_parts = ["Retrieved context from NASA mission archives:\n"]

    for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        meta = meta or {}
        mission = meta.get("mission", "unknown").replace("_", " ").title()
        source = meta.get("source", "unknown source")
        category = meta.get("document_category", "general").replace("_", " ").title()

        # A labelled header per chunk lets the LLM cite sources and notice
        # when two sources disagree (the system prompt asks it to).
        context_parts.append(f"[Source {i}] Mission: {mission} | Document: {source} | Type: {category}")

        if len(doc) > MAX_DOC_CHARS:
            doc = doc[:MAX_DOC_CHARS] + "... [truncated]"
        context_parts.append(doc + "\n")

    return "\n".join(context_parts)
    
if __name__ == "__main__":
    backends = discover_chroma_backends()
    for key, info in backends.items():
        print(key, "->", info["display_name"])
