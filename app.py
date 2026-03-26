import os
from dotenv import load_dotenv

load_dotenv()

import gradio as gr
from ingest import build_index, load_existing_index
from config import DOCS_DIR, TOP_K

query_engine = None


def _init_index():
    global query_engine
    try:
        index = load_existing_index()
        query_engine = index.as_query_engine(similarity_top_k=TOP_K)
        return "Index loaded — ready to query."
    except Exception:
        return "No index found — add PDFs to ./docs and click Re-index Documents."


def reindex_documents() -> str:
    global query_engine
    pdf_files = [f for f in os.listdir(DOCS_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        return f"No PDF files found in {DOCS_DIR}. Add PDFs and try again."
    try:
        index = build_index()
        query_engine = index.as_query_engine(similarity_top_k=TOP_K)
        return f"Re-indexed {len(pdf_files)} PDF(s) successfully."
    except Exception as e:
        return f"Re-index failed: {e}"


def chat(message: str, history: list) -> str:
    if query_engine is None:
        return "No index loaded. Add PDFs to ./docs and click Re-index Documents."

    response = query_engine.query(message)
    answer = str(response)

    refs = []
    seen = set()
    for node in response.source_nodes:
        fname = os.path.basename(node.metadata.get("file_name", "unknown"))
        page = node.metadata.get("page_label") or node.metadata.get("page")
        ref = f"{fname} (p.{page})" if page else fname
        if ref not in seen:
            seen.add(ref)
            refs.append(ref)

    if refs:
        answer += "\n\n📄 Sources: " + " · ".join(refs)

    return answer


def build_ui(initial_status: str) -> gr.Blocks:
    with gr.Blocks(title="PDF Knowledge Base") as demo:
        gr.Markdown(
            "# PDF Knowledge Base\n"
            "Drop PDFs into `./docs`, click **Re-index Documents**, then ask questions below."
        )

        with gr.Row():
            reindex_btn = gr.Button("Re-index Documents", variant="primary")
            status_box = gr.Textbox(
                value=initial_status, label="Status", interactive=False, scale=3
            )

        gr.ChatInterface(
            fn=chat,
            chatbot=gr.Chatbot(height=350, render_markdown=True),
            textbox=gr.Textbox(placeholder="Ask anything about your documents…", scale=7),
        )

        reindex_btn.click(fn=reindex_documents, outputs=status_box)

    return demo


if __name__ == "__main__":
    os.makedirs(DOCS_DIR, exist_ok=True)
    initial_status = _init_index()
    demo = build_ui(initial_status)
    demo.launch()
