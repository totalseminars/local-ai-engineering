"""
Episode 5.02 - Setting Up Your AI Dev Environment.

FULL SETUP WALKTHROUGH (run these in a terminal before this script):

    # Option 1: venv (built-in, no extra install needed)
    python3 -m venv .venv
    source .venv/bin/activate          # Linux/macOS
    # .venv\\Scripts\\activate           # Windows
    pip install --upgrade pip
    pip install ollama openai httpx tenacity

    # Option 2: uv (faster alternative)
    uv init my-ai-project && cd my-ai-project && uv venv
    source .venv/bin/activate

    # Verify Ollama is running
    ollama serve &                     # Start Ollama daemon if not running
    ollama pull llama3.1:8b            # Pull the model we'll use throughout

    # Test the connection
    python3 -c "import ollama; print(ollama.list())"
"""
import ollama

if __name__ == "__main__":
    # Verify Ollama connection
    print(ollama.list())
