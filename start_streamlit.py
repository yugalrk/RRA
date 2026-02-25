"""Startup script for Streamlit app with explicit host/port configuration."""

if __name__ == "__main__":
    import subprocess
    import sys
    
    # Use uv run to ensure we're using the correct virtual environment with streamlit
    subprocess.run(
        [
            "uv", "run", "--with", "streamlit", "streamlit", "run",
            "rag/streamlit_app.py",
            "--server.address=0.0.0.0",
            "--server.port=8501",
            "--server.headless=true",
            "--browser.gatherUsageStats=false"
        ]
    )
