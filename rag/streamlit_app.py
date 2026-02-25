"""Streamlit web UI for the RAG application."""

import streamlit as st
from pathlib import Path

from rag.pipeline import RAGPipeline
from rag.config import get_settings
from rag.logging_ import setup_logging

# Setup logging
setup_logging()

# Page config
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide",
)

# Initialize pipeline
@st.cache_resource
def get_pipeline():
    """Get or create the RAG pipeline."""
    return RAGPipeline()


def main():
    """Main Streamlit application."""
    st.title("📚RRA-RAG Research Assistant")
    st.markdown("Ask questions about your documents with AI-powered retrieval")

    # Initialize pipeline
    pipeline = get_pipeline()

    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Document management
        st.subheader("📁 Documents")
        
        if st.button("🔄 Reload Documents"):
            with st.spinner("Loading documents..."):
                try:
                    pipeline.load_documents(rebuild=True)
                    st.success("Documents loaded successfully!")
                except Exception as e:
                    st.error(f"Error: {e}")
        
        if st.button("🗑️ Clear All Documents"):
            pipeline.clear_vector_store()
            st.success("Vector store cleared!")
            st.rerun()
        
        # Show document count
        doc_count = pipeline.get_document_count()
        st.metric("Indexed Chunks", doc_count)
        
        # Settings
        st.subheader("🔧 Configuration")
        settings = get_settings()
        top_k = st.slider("Number of results", 1, 10, settings.top_k)
        
        # Info
        st.markdown("---")
        st.markdown("**Tips:**")
        st.markdown("- Add PDF/TXT/MD files to the `documents/` folder")
        st.markdown("- Click 'Reload Documents' after adding new files")
        st.markdown("- Ask questions in the chat below")

    # Main content area
    tab1, tab2 = st.tabs(["💬 Chat", "📊 Document Explorer"])

    with tab1:
        # Chat interface
        st.header("Ask Questions")
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        # Get answer with context
                        answer, docs = pipeline.generate_answer(
                            prompt, 
                            retrieve_k=top_k,
                            return_context=True
                        )
                        
                        # Display answer
                        st.markdown("### Answer")
                        st.markdown(answer)
                        
                        # Show sources
                        with st.expander("📄 View Source Documents"):
                            for i, doc in enumerate(docs):
                                st.markdown(f"**Source {i+1}:** {doc.metadata.get('file_name', 'Unknown')}")
                                st.markdown(f"```\n{doc.page_content[:300]}...\n```")
                                st.markdown("---")
                        
                        # Add to history
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                        
                    except Exception as e:
                        error_msg = f"Error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})

    with tab2:
        # Document explorer
        st.header("📊 Document Explorer")
        st.markdown("Process and explore your documents with AI-generated metadata")
        
        if st.button("🚀 Process Documents with AI"):
            with st.spinner("Processing documents... This may take a while..."):
                try:
                    processed_chunks = pipeline.process_documents_with_metadata(rebuild=True)
                    st.success(f"Processed {len(processed_chunks)} chunks!")
                    
                    # Display processed chunks
                    for chunk in processed_chunks[:5]:  # Show first 5
                        with st.expander(f"Chunk {chunk['chunk_id']}: {chunk['file_name']}"):
                            st.markdown("### Summary")
                            st.markdown(chunk['summary'])
                            
                            st.markdown("### Key Points")
                            for point in chunk['key_points']:
                                st.markdown(f"- {point}")
                            
                            st.markdown("### Suggested Questions")
                            for q in chunk['questions']:
                                st.markdown(f"- {q}")
                            
                            st.markdown("### Content Preview")
                            st.markdown(f"```\n{chunk['content'][:500]}...\n```")
                    
                    if len(processed_chunks) > 5:
                        st.info(f"And {len(processed_chunks) - 5} more chunks...")
                        
                except Exception as e:
                    st.error(f"Error processing documents: {e}")
        
        # Show current documents
        st.markdown("---")
        st.subheader("📁 Current Documents")
        
        if pipeline.get_document_count() > 0:
            st.info(f"Total indexed chunks: {pipeline.get_document_count()}")
            st.markdown("Use the chat to ask questions about your documents!")
        else:
            st.warning("No documents loaded. Add documents to the folder and click 'Reload Documents'")


if __name__ == "__main__":
    main()
