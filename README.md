
# Employee HR Assistant

An AI-powered employee support assistant designed to deliver grounded HR policy responses and automate salary estimations, with a focus on LLM evaluation, reliability, observability, and backend engineering.

The project demonstrates agentic workflows, Retrieval-Augmented Generation (RAG), deterministic evaluation, regression testing, structured output validation, asynchronous API streaming, and Docker containerisation.

## Key Engineering Achievements

| Metric | Result |
|---|---:|
| HR policy evaluation dataset | 30 test cases |
| Original agent evaluation pass rate | 86.67% (26/30) |
| Original evaluator regression accuracy | 40% (4/10) |
| Improved evaluator regression accuracy | 100% (10/10) |
| Evaluator accuracy improvement | +60 percentage points |
| Additional LLM calls for scorer testing | 0 |

The agent evaluation and evaluator regression results represent separate experiments. The improved scorer has not yet been used to rerun the complete 30-case agent evaluation.

## Features

- Autonomous tool selection using LangChain.
- Document-grounded question answering using RAG.
- Deterministic salary calculation.
- Structured response validation using Pydantic.
- Citation-based responses and grounded refusals.
- Automated evaluation and regression testing.
- Asynchronous response streaming using FastAPI and SSE.
- Prometheus-compatible application metrics.
- Structured logging and request correlation.
- Execution guardrails, timeouts, and capped retries.
- Docker-based containerisation.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Agent Framework | LangChain |
| LLM Integration | OpenRouter |
| Embeddings | Hugging Face Sentence Transformers |
| Vector Search | FAISS |
| Backend | FastAPI, Uvicorn |
| Validation | Pydantic |
| Testing | Pytest |
| Observability | Prometheus Client, JSON Logging |
| Containerisation | Docker |
| Dependency Management | uv, pip |

## System Architecture

The repository contains independently executable modules covering different stages of AI application development.

```mermaid
flowchart TD
    A[Employee Query] --> B[Tool-Calling Agent]
    B --> C[Policy Lookup Tool]
    B --> D[Salary Calculation Tool]
    C --> E[Response Generation]
    D --> E
    E --> F[Pydantic Validation]

    G[Employee Handbook] --> H[Document Chunking]
    H --> I[Hugging Face Embeddings]
    I --> J[FAISS Index]
    J --> K[Relevant Context]
    K --> L[Grounded LLM Response]
    L --> M[Citations or Refusal]

    M --> N[Evaluation Pipeline]
    M --> O[Observability]
    
    P[FastAPI SSE Service] --> Q[Docker Container]
```

The architecture represents the capabilities demonstrated across the project modules rather than a single fully integrated production service.

## Repository Structure

```text
Employee_HR_Assistant/
|
|-- agent_service/
|-- grounded_knowledge/
|-- streaming_ux/
|-- observability/
|-- deployment_and_evaluation/
|   |-- Dockerfile
|   |-- evaluation.py
|   |-- scoring.py
|
|-- data/
|   |-- employee_handbook.pdf
|
|-- tests/
|   |-- test_agent_service.py
|   |-- test_grounded_knowledge.py
|   |-- test_streaming_ux.py
|   |-- test_observability.py
|   |-- test_evaluation.py
|   |-- test_scoring.py
|
|-- outputs/
|   |-- evaluation.txt
|   |-- scoring_comparison.txt
|
|-- guardrails.py
|-- guardrails_evidence.py
|-- requirements.txt
|-- pyproject.toml
|-- .env.example
|-- .dockerignore
|-- .gitignore
|-- README.md
```

## 1. Agent Service

The agent service uses a LangChain tool-calling agent to select the appropriate capability based on the employee's request.

### Available Tools

| Tool | Responsibility |
|---|---|
| `search_company_docs` | Retrieve employee policy information |
| `calculate_monthly_salary` | Estimate gross monthly salary after unpaid leave |

The initial tool-calling implementation demonstrates policy lookup and salary calculation. The document-grounded retrieval pipeline is implemented separately in the grounded knowledge module.

### Salary Calculation

Salary estimation uses deterministic calculations rather than relying on the language model for arithmetic.

```text
Monthly Salary = Annual Salary / 12

Daily Salary = Monthly Salary / 30

LOP Deduction = Daily Salary x Unpaid Leave Days

Estimated Salary = Monthly Salary - LOP Deduction
```

The calculation excludes taxes, provident fund, bonuses, benefits, and other payroll adjustments.

### Run the Agent

```bash
uv run python -m agent_service.agent_service
```

## 2. Grounded Knowledge and RAG

The retrieval pipeline uses a fictional employee handbook as its knowledge source.

### Retrieval Configuration

| Parameter | Configuration |
|---|---|
| Document loader | PyPDFLoader |
| Text splitter | RecursiveCharacterTextSplitter |
| Chunk size | 1000 characters |
| Chunk overlap | 150 characters |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector index | FAISS |

The retrieved context is supplied to the language model to generate policy-grounded responses.

### Grounded Response Contract

```python
class GroundedResponse(BaseModel):
    answer: str
    citations: list[str]
    refused: bool
```

The response schema supports:

- Grounded answers with supporting page citations.
- Explicit refusal when sufficient information is unavailable.
- Structured validation of generated responses.

The refusal mechanism reduces the risk of presenting unsupported information as an official company policy.

### Example

**Question**

How many paid annual leave days do full-time employees receive?

**Expected answer**

18 paid annual leave days.

For undocumented policies, the assistant is instructed to return a refusal instead of inventing an answer.

### Run Grounded Knowledge

```bash
uv run python -m grounded_knowledge.grounded_knowledge
```

## 3. LLM Evaluation

The evaluation dataset contains 30 manually defined test cases.

| Case Category | Count |
|---|---:|
| Supported handbook questions | 21 |
| Unsupported questions | 9 |
| Total | 30 |

The dataset covers leave policies, payroll, employment conditions, expense claims, credential security, employee benefits, and unsupported requests.

### Original Evaluation Results

| Metric | Result |
|---|---:|
| Total cases | 30 |
| Passed | 26 |
| Failed | 4 |
| Pass rate | 86.67% |

The original evaluation used deterministic substring matching and refusal-state validation.

Recorded results:

[Original Agent Evaluation](outputs/evaluation.txt)

## 4. Evaluator Improvement and Regression Testing

### Problem Identified

Analysis of failed evaluation cases revealed limitations in the original substring-based scoring mechanism.

The evaluator could reject valid answers because of formatting differences and incorrectly accept answers containing partial numeric matches.

| Scoring Issue | Example |
|---|---|
| Written-number mismatch | `3` versus `three` |
| Unicode whitespace mismatch | Different whitespace in `31 March` |
| Partial numeric matching | `18` incorrectly matching `180` |
| Numeric formatting mismatch | `20,000` versus `20000` |

These inconsistencies could produce false positives and false negatives during automated evaluation.

### Solution

The scoring logic was separated from agent execution into an independently testable module.

The improved scorer incorporates:

- Unicode text normalisation.
- Case-insensitive comparison.
- Whitespace normalisation.
- Written-number conversion.
- Numeric formatting normalisation.
- Boundary-based matching.
- Explicit refusal-state validation.

### Regression Results

Both scoring implementations were compared against the same 10 labelled regression scenarios.

| Metric | Original | Improved |
|---|---:|---:|
| Regression scenarios | 10 | 10 |
| Correct scoring decisions | 4 | 10 |
| Incorrect scoring decisions | 6 | 0 |
| Scoring accuracy | 40% | 100% |

**Result: A 60-percentage-point improvement in deterministic scoring accuracy across 10 targeted regression scenarios.**

The comparison was executed locally without additional LLM API calls.

### Reproduce the Results

```bash
python -m pytest tests/test_scoring.py -v
python -m tests.test_scoring
```

### Implementation and Evidence

- [Scoring Module](deployment_and_evaluation/scoring.py)
- [Evaluation Pipeline](deployment_and_evaluation/evaluation.py)
- [Regression Tests](tests/test_scoring.py)
- [Scoring Comparison Results](outputs/scoring_comparison.txt)

### Evaluation Limitations

The regression accuracy measures scoring correctness on targeted edge cases, not general LLM accuracy.

Deterministic matching does not fully resolve semantic contradictions, negation, or contextual factual errors.

The original 30-case agent evaluation has not been rerun using the improved scorer.

### Run the Agent Evaluation

```bash
uv run python -m deployment_and_evaluation.evaluation
```

This command invokes the language model and may consume API credits.

## 5. Streaming API

The project implements asynchronous response streaming using FastAPI and Server-Sent Events (SSE).

Instead of waiting for the entire response to finish, the streaming service exposes retrieval progress, model-generated chunks, and completion events.

### Streaming Events

| Event | Purpose |
|---|---|
| `step` | Reports execution progress |
| `token` | Streams generated text |
| `done` | Indicates successful completion |
| `error` | Reports invalid requests or execution failures |

### Start the API

```bash
uv run uvicorn streaming_ux.streaming_ux:app
```

### API Endpoint

```text
GET /stream?question=<employee_question>
```

### API Documentation

```text
http://127.0.0.1:8000/docs
```

### Example Request

```bash
curl.exe -N "http://127.0.0.1:8000/stream?question=How%20many%20annual%20leave%20days%20do%20employees%20receive"
```

## 6. Observability and Monitoring

The observability module provides request-level instrumentation using structured logging, correlation IDs, and Prometheus-compatible metrics.

### Application Metrics

| Metric | Type | Purpose |
|---|---|---|
| `hr_assistant_requests_total` | Counter | Total requests |
| `hr_assistant_errors_total` | Counter | Failed requests |
| `hr_assistant_refusals_total` | Counter | Grounded refusals |
| `hr_assistant_request_latency_seconds` | Histogram | Request latency distribution |

### Correlation IDs

Each observable request receives a unique identifier that associates related execution events and simplifies failure investigation.

### Latency Monitoring

The observability module generates a structured alert event when request latency exceeds five seconds.

### Refusal Monitoring

Grounded refusals are tracked separately from application errors because refusing an unsupported question represents valid application behaviour.

### Run Observability

```bash
uv run python -m observability.observability
```

The project implements Prometheus-compatible instrumentation through the Python client library. A separately deployed Prometheus server and Grafana dashboard are outside the current project scope.

## 7. Reliability and Guardrails

The application demonstrates several execution safeguards.

| Guardrail | Purpose |
|---|---|
| Execution step limit | Prevent uncontrolled agent loops |
| Operation timeout | Limit waiting time |
| Capped retries | Recover from transient failures |
| Input validation | Reject invalid requests |
| Token budget enforcement | Restrict oversized inputs |
| Output validation | Enforce response schemas |

Shared guardrail logic is available in:

[guardrails.py](guardrails.py)

### Run Guardrail Evidence

```bash
uv run python guardrails_evidence.py
```

## 8. Automated Testing

The project includes automated tests covering agent behaviour, retrieval, structured responses, streaming, evaluation, and observability.

| Test Module | Coverage |
|---|---|
| `test_agent_service.py` | Agent execution and tool selection |
| `test_grounded_knowledge.py` | Retrieval, citations, and refusals |
| `test_streaming_ux.py` | SSE events and error handling |
| `test_observability.py` | Metrics, correlation IDs, and alerts |
| `test_evaluation.py` | Evaluation dataset and response scoring |
| `test_scoring.py` | Deterministic scorer regression cases |

### Run Local Scoring Tests

```bash
python -m pytest tests/test_scoring.py -v
```

These scoring tests do not invoke an LLM.

### Run the Complete Test Suite

```bash
uv run pytest tests/ -v
```

Some integration tests invoke the language model and may consume API credits.

## 9. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- uv or pip
- An OpenRouter API key
- Docker (optional)

### Clone the Repository

```bash
git clone https://github.com/hurshitagupta/Employee_HR_Assistant.git
cd Employee_HR_Assistant
```

### Install Dependencies

```bash
uv sync
```

Alternatively, install the dependencies from `requirements.txt` into an active virtual environment.

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file using `.env.example`.

```env
OPENROUTER_API_KEY=your_api_key
MODEL_NAME=your_model_name
BASE_URL=https://openrouter.ai/api/v1
```

Use valid model configuration and keep API credentials private.

## 10. Docker Containerisation

The FastAPI streaming service can be packaged into a Docker image for consistent execution across environments.

### Build the Image

```bash
docker build -f deployment_and_evaluation/Dockerfile -t employee-hr-assistant .
```

### Run the Container

```bash
docker run -d --env-file .env -p 8000:8000 --name employee-hr-container employee-hr-assistant
```

### Inspect Container Logs

```bash
docker logs employee-hr-container
```

### Stop the Container

```bash
docker stop employee-hr-container
```

The API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

API credentials are supplied at runtime rather than being embedded in the Docker image.

## 11. Current Limitations and Future Enhancements

- Extend evaluation beyond deterministic matching to semantic and rubric-based assessment.
- Expand regression coverage using independently labelled, unseen evaluation cases.
- Rerun the complete agent evaluation using the improved scorer.
- Integrate the independently implemented project modules into a unified service.
- Introduce continuous evaluation through CI/CD.
- Configure a dedicated Prometheus server and monitoring dashboards.
- Implement authentication and production-grade access controls.
- Add sensitive-data redaction to application logs.

## Data and Project Scope

The Employee Handbook used in this project represents a fictional organisation, Northstar Digital Solutions Pvt. Ltd.

All company policies are synthetic and used solely for development and evaluation purposes.

This is an independently developed engineering portfolio project demonstrating AI application development, evaluation, reliability, and operational instrumentation.

## Author

**Hurshita Gupta**

AI Engineer | Agentic AI | LLM Evaluation

[GitHub](https://github.com/hurshitagupta)
