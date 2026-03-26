"""Run this to diagnose retrieval issues: python debug.py"""
import os
from dotenv import load_dotenv
load_dotenv()

from ingest import load_existing_index, _load_pdfs
from config import TOP_K

# 1. Check raw text extracted from PDFs
print("=" * 60)
print("RAW TEXT EXTRACTION")
print("=" * 60)
docs = _load_pdfs()
for doc in docs:
    print(f"\nFile: {doc.metadata.get('file_name')}")
    print(f"Text length: {len(doc.text)} chars")
    print(f"First 500 chars:\n{doc.text[:500]}")
    print("-" * 40)

# 2. Check what chunks are retrieved for a query
print("\n" + "=" * 60)
print("RETRIEVAL TEST")
print("=" * 60)
query = input("\nEnter your query to test retrieval: ")

index = load_existing_index()
retriever = index.as_retriever(similarity_top_k=TOP_K)
nodes = retriever.retrieve(query)

print(f"\nRetrieved {len(nodes)} chunks:\n")
for i, node in enumerate(nodes, 1):
    print(f"--- Chunk {i} (score: {node.score:.4f}) ---")
    print(f"File: {node.metadata.get('file_name')}")
    print(f"Page: {node.metadata.get('page_label') or node.metadata.get('page')}")
    print(f"Text:\n{node.text[:300]}")
    print()
