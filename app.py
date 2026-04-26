import boto3
import json
import sys
from datetime import datetime
from pathlib import Path


# ─────────────────────────────────────────
# Load config.json — single source of truth
# ─────────────────────────────────────────

CONFIG_FILE = Path(__file__).parent / "config.json"

def load_config() -> dict:
    """Load and validate config.json at startup."""
    if not CONFIG_FILE.exists():
        print(f"❌ config.json not found at: {CONFIG_FILE}")
        print("   → Make sure config.json is in the same folder as app.py")
        sys.exit(1)

    with open(CONFIG_FILE, "r") as f:
        config = json.load(f)

    # Validate required keys exist
    kb_config = config.get("knowledgeBaseConfiguration", {})
    required = ["knowledgeBaseId", "modelArn"]
    missing = [k for k in required if not kb_config.get(k)]

    if missing:
        print(f"❌ config.json is missing required keys: {missing}")
        sys.exit(1)

    return config


# Load config once at startup
RAG_CONFIG = load_config()

# Extract values for display/logging
KB_CONFIG     = RAG_CONFIG["knowledgeBaseConfiguration"]
KB_ID         = KB_CONFIG["knowledgeBaseId"]
MODEL_ARN     = KB_CONFIG["modelArn"]
REGION        = MODEL_ARN.split(":")[3]   # extract region from ARN
MODEL_NAME    = MODEL_ARN.split("/")[-1]  # extract model name from ARN


# ─────────────────────────────────────────
# AWS Client
# ─────────────────────────────────────────

def init_client():
    """Initialize Bedrock agent runtime client using region from config."""
    try:
        client = boto3.client("bedrock-agent-runtime", region_name=REGION)
        print(f"✅ Connected to AWS Bedrock")
        print(f"   Region   : {REGION}")
        print(f"   Model    : {MODEL_NAME}")
        print(f"   KB ID    : {KB_ID}")
        return client
    except Exception as e:
        print(f"❌ Failed to connect: {e}")
        print("   → Run: aws configure")
        sys.exit(1)


# ─────────────────────────────────────────
# Core RAG Query
# ─────────────────────────────────────────

def query_knowledge_base(client, question: str, session_id: str = None) -> dict:
    """
    Query Bedrock Knowledge Base using config.json settings.
    Supports multi-turn conversation via session_id.
    """
    params = {
        "input": {"text": question},
        "retrieveAndGenerateConfiguration": RAG_CONFIG
    }

    if session_id:
        params["sessionId"] = session_id

    try:
        response = client.retrieve_and_generate(**params)

        answer         = response.get("output", {}).get("text", "No answer returned.")
        new_session_id = response.get("sessionId", "")

        # Parse citations from retrieved references
        citations = []
        for citation in response.get("citations", []):
            for ref in citation.get("retrievedReferences", []):
                citations.append({
                    "text":   ref.get("content", {}).get("text", ""),
                    "source": ref.get("location", {})
                                 .get("s3Location", {})
                                 .get("uri", "Unknown source")
                })

        return {
            "answer":     answer,
            "citations":  citations,
            "session_id": new_session_id,
            "success":    True
        }

    except client.exceptions.ResourceNotFoundException:
        return {
            "answer":  "",
            "error":   f"Knowledge Base '{KB_ID}' not found. Check knowledgeBaseId in config.json.",
            "success": False
        }
    except client.exceptions.AccessDeniedException:
        return {
            "answer":  "",
            "error":   "Access denied. Check your IAM permissions for Bedrock.",
            "success": False
        }
    except client.exceptions.ValidationException as e:
        return {
            "answer":  "",
            "error":   f"Validation error: {str(e)} — Check modelArn in config.json.",
            "success": False
        }
    except Exception as e:
        return {
            "answer":  "",
            "error":   str(e),
            "success": False
        }


# ─────────────────────────────────────────
# Output Formatting
# ─────────────────────────────────────────

def print_response(result: dict, question: str):
    """Pretty print the RAG response with citations."""
    print("\n" + "═" * 65)
    print(f"  Q: {question}")
    print("═" * 65)

    if not result["success"]:
        print(f"  ❌ Error: {result['error']}")
        print("═" * 65)
        return

    print(f"\n  A: {result['answer']}\n")

    if result["citations"]:
        print(f"  📄 Sources ({len(result['citations'])} retrieved):")
        for i, c in enumerate(result["citations"], 1):
            filename = c["source"].split("/")[-1]
            snippet  = c["text"][:130].replace("\n", " ").strip()
            print(f"\n     [{i}] {filename}")
            print(f"         \"{snippet}...\"")
    else:
        print("  ℹ️  No source citations returned.")

    if result.get("session_id"):
        print(f"\n  🔗 Session: {result['session_id'][:45]}...")

    print("═" * 65)


def print_debug(session_id: str):
    """Show current runtime config — type 'debug' in chat."""
    print("\n" + "─" * 65)
    print("  DEBUG — Current Configuration")
    print("─" * 65)
    print(f"  Config file : {CONFIG_FILE}")
    print(f"  Region      : {REGION}")
    print(f"  Model       : {MODEL_NAME}")
    print(f"  KB ID       : {KB_ID}")
    print(f"  Session ID  : {session_id or 'None (new session)'}")
    vec = KB_CONFIG.get("retrievalConfiguration", {}) \
                   .get("vectorSearchConfiguration", {})
    print(f"  Top-K docs  : {vec.get('numberOfResults', 'N/A')}")
    gen = KB_CONFIG.get("generationConfiguration", {}) \
                   .get("inferenceConfig", {}) \
                   .get("textInferenceConfig", {})
    print(f"  Temperature : {gen.get('temperature', 'N/A')}")
    print(f"  Max tokens  : {gen.get('maxTokens', 'N/A')}")
    print("─" * 65)


# ─────────────────────────────────────────
# Run Modes
# ─────────────────────────────────────────

def single_query_mode(client):
    """Quick single query — python app.py --once"""
    question = "What is the name of the company?"
    print(f"\n🔍 Single query: \"{question}\"")
    result = query_knowledge_base(client, question)
    print_response(result, question)


def interactive_chat_mode(client):
    """
    Multi-turn interactive chat loop.
    Session ID persists across turns so Bedrock retains context.

    Commands:
      debug  → show current config
      reset  → start new session
      quit   → exit
    """
    print("\n" + "─" * 65)
    print("  DocuMind AI — RAG Chatbot  (Local Test Mode)")
    print(f"  Knowledge Base : {KB_ID}")
    print(f"  Model          : {MODEL_NAME}")
    print("─" * 65)
    print("  Commands: 'debug' | 'reset' | 'quit'")
    print("─" * 65)

    session_id = None
    turn       = 0

    while True:
        try:
            question = input("\n  You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Session ended. Goodbye!")
            break

        if not question:
            continue

        # ── Built-in commands ──
        if question.lower() in ("quit", "exit", "q"):
            print("\n  Session ended. Goodbye!")
            break

        if question.lower() == "reset":
            session_id = None
            turn       = 0
            print("  🔄 Session reset — starting fresh conversation.")
            continue

        if question.lower() == "debug":
            print_debug(session_id)
            continue

        # ── Query Bedrock ──
        turn += 1
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"\n  [{ts}] Turn {turn} — querying knowledge base...")

        result = query_knowledge_base(client, question, session_id)

        # Persist session ID for follow-up context
        if result["success"] and result.get("session_id"):
            session_id = result["session_id"]

        print_response(result, question)


# ─────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────

def main():
    """
    Usage:
      python app.py          →  interactive multi-turn chat
      python app.py --once   →  single test query then exit
    """
    client = init_client()

    if "--once" in sys.argv:
        single_query_mode(client)
    else:
        interactive_chat_mode(client)


if __name__ == "__main__":
    main()