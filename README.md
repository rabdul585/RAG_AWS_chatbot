# DocuMind AI — RAG Chatbot with Amazon Bedrock

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that leverages AWS Bedrock's Claude Haiku 4.5 model to answer questions about your documents with cited sources.

---

## 📋 Table of Contents

1. [Concept Overview](#concept-overview)
2. [Architecture](#architecture)
3. [Prerequisites](#prerequisites)
4. [Setup & Installation](#setup--installation)
5. [Configuration](#configuration)
6. [Usage](#usage)
7. [How It Works (Step-by-Step)](#how-it-works-step-by-step)
8. [Features](#features)
9. [Troubleshooting](#troubleshooting)

---

## 🧠 Concept Overview

### What is RAG (Retrieval-Augmented Generation)?

**RAG** is a technique that combines document retrieval with generative AI to provide accurate, contextual answers:

- **Retrieval**: Search a knowledge base of documents to find relevant information
- **Augmentation**: Feed retrieved documents to the LLM as context
- **Generation**: The LLM generates a response grounded in the retrieved documents

### Why Use RAG?

| Problem | Solution |
|---------|----------|
| LLM hallucinations (making up answers) | Ground responses in real documents |
| Outdated training data | Use your current documents as source of truth |
| Need for citations | Retrieve and cite specific sources |
| Cost of fine-tuning | Use vector search + prompt engineering |

### Architecture Components

- **AWS Bedrock**: Managed AI service hosting Claude models
- **Knowledge Base**: Vector-searchable document repository
- **Claude Haiku 4.5**: Fast, efficient LLM for generating responses
- **Vector Embeddings**: Convert documents to semantic representations for similarity search
- **Session Management**: Multi-turn conversations with context persistence

---

## 🏗️ Architecture

### System Architecture Diagram

```mermaid
graph TD
    User["👤 User Input<br/>(Question)"]
    AppPy["🐍 app.py<br/>(Chat Interface)"]
    ConfigJSON["⚙️ config.json<br/>(Configuration)"]
    
    User -->|Query| AppPy
    ConfigJSON -->|Load Settings| AppPy
    
    AppPy -->|invoke_api| BedrockRuntime["🚀 Bedrock Agent Runtime<br/>(Orchestrator)"]
    
    BedrockRuntime -->|retrieve_documents| KB["📚 Knowledge Base<br/>(Vector DB)"]
    KB -->|top-k results| RetrievedDocs["📄 Retrieved Documents<br/>(with embeddings)"]
    
    RetrievedDocs -->|context| BedrockRuntime
    BedrockRuntime -->|generate_response| Claude["🧠 Claude Haiku 4.5<br/>(LLM)"]
    Claude -->|answer + citations| Response["✅ Response<br/>(Answer + Sources)"]
    
    Response -->|display| AppPy
    AppPy -->|session_id| SessionStore["💾 Session Storage<br/>(Multi-turn context)"]
    SessionStore -->|context| BedrockRuntime
    
    AppPy -->|print| User
    
    style User fill:#e1f5e1
    style Claude fill:#fff4e1
    style KB fill:#e1f0ff
    style Response fill:#e1f5e1
```

### Data Flow Sequence

```mermaid
sequenceDiagram
    actor User
    participant App as app.py
    participant Config as config.json
    participant Bedrock as AWS Bedrock
    participant KB as Knowledge Base
    participant LLM as Claude Haiku 4.5
    
    User->>App: Enter question
    App->>Config: Load KB settings
    App->>Bedrock: invoke retrieve_and_generate()
    Bedrock->>KB: Vector search (semantic similarity)
    KB-->>Bedrock: Return top-5 matching documents
    Bedrock->>LLM: Send question + context
    LLM-->>Bedrock: Generate answer
    Bedrock-->>App: Return response + citations
    App->>App: Format & print response
    App-->>User: Display answer + sources
    Note over App,KB: Session ID persisted for multi-turn
```

---

## ✅ Prerequisites

Before starting, ensure you have:

### 1. **AWS Account & Credentials**
   - [ ] AWS Account with Bedrock access
   - [ ] AWS CLI configured: `aws configure`
   - [ ] IAM permissions for:
     - `bedrock:InvokeModel`
     - `bedrock-agent:InvokeAgent`
     - `bedrock-agent-runtime:InvokeAgent`

### 2. **Knowledge Base Created**
   - [ ] AWS Bedrock Knowledge Base created and indexed
   - [ ] Knowledge Base ID available (format: `XXXXXXXXXXXX`)
   - [ ] Documents uploaded and indexed

### 3. **Model Access**
   - [ ] Claude Haiku 4.5 model enabled in your region
   - [ ] Inference profile ARN (format: `arn:aws:bedrock:region:account:inference-profile/model-name`)

### 4. **Python Environment**
   - [ ] Python 3.8+ installed
   - [ ] Virtual environment created

---

## 🚀 Setup & Installation

### Step 1: Clone/Navigate to Project

```bash
cd d:\RAG\Amazon\ RAG\chatbot_userguide
```

### Step 2: Create Virtual Environment

```bash
# Create venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install boto3
```

**Boto3** is the AWS SDK for Python. It includes Bedrock support.

### Step 4: Configure AWS Credentials

Ensure AWS credentials are configured:

```bash
aws configure
```

You'll be prompted for:
- AWS Access Key ID
- AWS Secret Access Key
- Default region (e.g., `ap-south-2`, `us-east-1`)
- Output format (leave as `json`)

### Step 5: Verify Connection

Test your AWS setup:

```bash
aws bedrock list-foundation-models --region ap-south-2
```

---

## ⚙️ Configuration

### config.json Structure

The `config.json` file is the single source of truth for all RAG settings:

```json
{
  "type": "KNOWLEDGE_BASE",
  "knowledgeBaseConfiguration": {
    "knowledgeBaseId": "NS8D8YUMLZ",
    "modelArn": "arn:aws:bedrock:ap-south-2:YOUR-ACCOUNT-ID:inference-profile/global.anthropic.claude-haiku-4-5-20251001-v1:0",
    "retrievalConfiguration": {
      "vectorSearchConfiguration": {
        "numberOfResults": 5
      }
    },
    "generationConfiguration": {
      "inferenceConfig": {
        "textInferenceConfig": {
          "temperature": 0,
          "maxTokens": 2048,
          "stopSequences": ["\nObservation"]
        }
      }
    },
    "orchestrationConfiguration": {
      "inferenceConfig": {
        "textInferenceConfig": {
          "temperature": 0,
          "maxTokens": 2048,
          "stopSequences": ["\nObservation"]
        }
      }
    }
  }
}
```

### Configuration Parameters

| Parameter | Purpose | Example |
|-----------|---------|---------|
| `knowledgeBaseId` | Your Bedrock KB identifier | `NS8D8YUMLZ` |
| `modelArn` | Full ARN of the model | `arn:aws:bedrock:ap-south-2:...` |
| `numberOfResults` | Top-K documents to retrieve | `5` |
| `temperature` | Response randomness (0-1) | `0` (deterministic) |
| `maxTokens` | Max response length | `2048` |
| `stopSequences` | End response at these tokens | `["\nObservation"]` |

### How to Update config.json

1. **Find your Knowledge Base ID**:
   ```bash
   aws bedrock-agent list-knowledge-bases --region ap-south-2
   ```

2. **Find your Model ARN**:
   ```bash
   aws bedrock list-foundation-models --region ap-south-2 | grep claude
   ```

3. **Edit `config.json`** with your values:
   ```bash
   # Windows
   notepad config.json
   
   # macOS/Linux
   nano config.json
   ```

---

## 💻 Usage

### Interactive Chat Mode (Default)

Start a multi-turn conversation:

```bash
python app.py
```

**Output**:
```
─────────────────────────────────────────────────────────────
  DocuMind AI — RAG Chatbot  (Local Test Mode)
  Knowledge Base : NS8D8YUMLZ
  Model          : claude-haiku-4-5-20251001-v1:0
─────────────────────────────────────────────────────────────
  Commands: 'debug' | 'reset' | 'quit'
─────────────────────────────────────────────────────────────

  You: What is the company policy on remote work?
```

### Single Query Mode

Run a quick test query:

```bash
python app.py --once
```

**Output**:
```
🔍 Single query: "What is the name of the company?"
═════════════════════════════════════════════════════════════
  Q: What is the name of the company?
═════════════════════════════════════════════════════════════

  A: Based on the knowledge base documents, the company name is...

  📄 Sources (2 retrieved):
     [1] employee_handbook.pdf
         "Our company, established in 2010..."

     [2] about_us.txt
         "We are a global technology firm..."
═════════════════════════════════════════════════════════════
```

### Built-in Commands

During interactive mode, type these commands:

| Command | Purpose |
|---------|---------|
| `debug` | Show current configuration and session info |
| `reset` | Start a new session (clear context) |
| `quit` or `exit` | Exit the chatbot |

**Example**:
```
  You: debug
  
  ─────────────────────────────────────────────────────────────
    DEBUG — Current Configuration
  ─────────────────────────────────────────────────────────────
    Config file : D:\RAG\Amazon RAG\chatbot_userguide\config.json
    Region      : ap-south-2
    Model       : claude-haiku-4-5-20251001-v1:0
    KB ID       : NS8D8YUMLZ
    Session ID  : bedrock-agent-XXXXX...
    Top-K docs  : 5
    Temperature : 0
    Max tokens  : 2048
  ─────────────────────────────────────────────────────────────
```

---

## 🔄 How It Works (Step-by-Step)

### Flow Diagram

```mermaid
graph LR
    A["🟢 User enters question"]
    B["📂 Load config.json"]
    C["🔌 Connect to AWS Bedrock"]
    D["🔍 Vector search in KB"]
    E["📄 Retrieve top-5 documents"]
    F["🧠 Send to Claude with context"]
    G["✍️ Generate response"]
    H["📌 Add citations"]
    I["💬 Display to user"]
    
    A --> B --> C --> D --> E
    E --> F --> G --> H --> I
    I -->|session_id| J["💾 Store session"]
    J -->|next turn| A
    
    style A fill:#e1f5e1
    style I fill:#e1f5e1
    style F fill:#fff4e1
```

### Detailed Step-by-Step Process

#### **Step 1: Configuration Loading**
```python
# Load and validate config.json
RAG_CONFIG = load_config()

# Extract key values
KB_ID = "NS8D8YUMLZ"
MODEL_ARN = "arn:aws:bedrock:ap-south-2:...:inference-profile/claude-haiku..."
REGION = "ap-south-2"
```

**Purpose**: Validate that all required settings exist before connecting to AWS.

---

#### **Step 2: AWS Connection**
```python
client = boto3.client("bedrock-agent-runtime", region_name=REGION)
```

**Purpose**: Create authenticated connection to AWS Bedrock using your AWS credentials.

---

#### **Step 3: Query Preparation**
```python
params = {
    "input": {"text": "What is company policy?"},
    "retrieveAndGenerateConfiguration": RAG_CONFIG
}
```

**Purpose**: Structure the request with question and retrieval settings.

---

#### **Step 4: Knowledge Base Search**
```
User Question: "What is company policy?"
         ↓
  Vector Embedding (semantic representation)
         ↓
  Search Knowledge Base (vector similarity)
         ↓
  Return Top-5 Most Similar Documents
```

**Purpose**: Find the most relevant documents without requiring exact keyword matches.

---

#### **Step 5: Context Augmentation**
```
Retrieved Documents + User Question
           ↓
Combine into context prompt:
"Question: What is company policy?

Context from documents:
1. [employee_handbook.pdf] Remote work policy states...
2. [policy_guide.txt] Company policy on flexible hours...
3. ..."
```

**Purpose**: Give Claude factual information to ground its response.

---

#### **Step 6: LLM Generation**
```
Claude Haiku 4.5 processes:
  • User question
  • Retrieved context
  • Generation parameters (temperature=0, maxTokens=2048)
         ↓
  Generates coherent, contextual response
```

**Purpose**: Generate natural language answer based on context.

---

#### **Step 7: Citation Extraction**
```python
citations = []
for citation in response.get("citations", []):
    for ref in citation.get("retrievedReferences", []):
        citations.append({
            "text": ref.get("content", {}).get("text"),
            "source": ref.get("location", {}).get("s3Location", {}).get("uri")
        })
```

**Purpose**: Track which documents were used, enabling source attribution.

---

#### **Step 8: Response Display**
```
═══════════════════════════════════
  Q: What is company policy?
═══════════════════════════════════

  A: Company policy on remote work allows...

  📄 Sources (2 retrieved):
     [1] employee_handbook.pdf
         "Remote work policy states..."
     [2] policy_guide.txt
         "Flexible hours are..."

  🔗 Session: bedrock-agent-XXXXX...
═══════════════════════════════════
```

**Purpose**: Present answer clearly with evidence trail.

---

#### **Step 9: Session Persistence**
```python
# Store session ID for next turn
session_id = result.get("session_id")

# Next question uses same session
result = query_knowledge_base(client, next_question, session_id)
```

**Purpose**: Maintain conversation context across multiple turns (multi-turn RAG).

---

## ✨ Features

### ✅ Multi-Turn Conversations
- Bedrock maintains session context automatically
- Follow-up questions understand previous context
- Session ID persists until reset

### ✅ Citation Support
- Every answer includes source documents
- Full S3 paths to original documents
- Text snippets from each source

### ✅ Error Handling
- Graceful handling of missing KB
- IAM permission verification
- Model validation errors

### ✅ Configuration Management
- Single `config.json` for all settings
- Automatic validation on startup
- Easy adjustment of retrieval/generation parameters

### ✅ Session Management
- Built-in `reset` command for new conversation
- Persistent context for multi-turn RAG
- Session ID tracking in debug output

---

## 🔧 Troubleshooting

### ❌ Error: `config.json not found`

**Cause**: File is in wrong location

**Solution**:
```bash
# Ensure config.json is in same folder as app.py
ls -la config.json

# If missing, create it with correct settings
cp config.template.json config.json
```

---

### ❌ Error: `Knowledge Base 'XXXX' not found`

**Cause**: KB ID is incorrect or doesn't exist

**Solution**:
```bash
# List your KBs
aws bedrock-agent list-knowledge-bases --region ap-south-2

# Update config.json with correct ID
```

---

### ❌ Error: `ValidationException — Check modelArn`

**Cause**: Model ARN is invalid or model isn't enabled

**Solution**:
```bash
# List available models in your region
aws bedrock list-foundation-models --region ap-south-2 | grep claude

# Update modelArn in config.json
```

---

### ❌ Error: `AccessDeniedException`

**Cause**: IAM role lacks Bedrock permissions

**Solution**:
```bash
# Verify AWS credentials
aws sts get-caller-identity

# Check IAM permissions (requires admin)
# Add bedrock:InvokeModel and bedrock-agent-runtime:InvokeAgent
```

---

### ❌ Slow Responses

**Cause**: 
- Too many documents retrieved (`numberOfResults`)
- High `maxTokens` setting
- Network latency

**Solution**:
1. Reduce `numberOfResults` to 3-5 in config.json
2. Lower `maxTokens` to 1024
3. Test network connection: `ping api.bedrock.amazonaws.com`

---

### ❌ Answer is empty or generic

**Cause**: 
- KB has no relevant documents
- Documents aren't indexed properly
- Vector search isn't finding matches

**Solution**:
1. Verify KB contains related documents
2. Try different phrasing in your question
3. Check KB indexing status in AWS console

---

## 📊 Architecture Benefits

| Aspect | Benefit |
|--------|---------|
| **Scalability** | Bedrock handles scaling, you pay per token |
| **Accuracy** | Grounded in real documents, reduces hallucinations |
| **Freshness** | Always uses current KB documents |
| **Traceability** | Every answer backed by citations |
| **Cost-Effective** | Haiku is 10x cheaper than Opus |
| **Multi-Turn** | Conversation context automatically maintained |

---

## 📚 Additional Resources

- [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [Bedrock Knowledge Base Guide](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html)
- [Boto3 Bedrock Reference](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/bedrock-agent-runtime.html)
- [Claude Model Cards](https://www.anthropic.com/claude)

---

## 📝 License

See `LICENSE` file in the repository root.

---

## 🤝 Support

For issues or questions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review AWS CloudWatch logs for Bedrock
3. Run `debug` command to verify configuration
4. Check Knowledge Base indexing status in AWS console

---

**Last Updated**: April 2026 | **Version**: 1.0
