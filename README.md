# MultiAgenticAI — Multi-Agent Research & Content Generation System

An AI-powered multi-agent system built with **LangGraph, Python, and Model Context Protocol (MCP)** that automates research, analysis, content generation, and quality review through a coordinated workflow of specialized AI agents.

## Overview

MultiAgenticAI uses a supervisor-driven architecture to coordinate specialized agents. Depending on the task, the system can gather information through web research, analyze findings, generate content, and evaluate the output against quality criteria.

If the reviewer rejects a draft, a reflection agent identifies areas for improvement and sends feedback back into the workflow for another iteration.

## Key Features

- **Multi-Agent Orchestration:** Coordinates specialized agents through a LangGraph state graph.
- **Supervisor Agent:** Determines the next action and routes work to the appropriate agent.
- **Research Agent:** Generates focused search queries and gathers information using MCP-connected research tools.
- **Analyst Agent:** Interprets research findings and extracts useful insights.
- **Writer Agent:** Generates content using the available research and analysis.
- **Reviewer Agent:** Evaluates generated content and determines whether it meets quality requirements.
- **Reflection Agent:** Uses reviewer feedback to guide improvements when content is rejected.
- **Structured Outputs:** Uses Pydantic models to validate structured LLM responses.
- **Concurrent Research:** Uses Python's asynchronous programming and `asyncio.gather()` to execute multiple searches concurrently.
- **Conditional Routing:** Dynamically controls workflow transitions based on agent decisions and review outcomes.
- **Testing:** Includes unit tests for individual agents and integration tests for workflow behavior.

## Architecture

```mermaid
flowchart TD
    A([User Topic]) --> B[Supervisor Agent]
    B -->|Research needed| C[Research Agent]
    B -->|Analysis needed| D[Analyst Agent]
    B -->|Write directly| E[Writer Agent]
    C --> D
    D --> E
    E --> F[Reviewer Agent]
    F -->|Approved| G([End])
    F -->|Rejected| H[Reflection Agent]
    H --> B
```

The supervisor selects the next action, while the reviewer and reflection loop supports iterative content improvement. Research and analysis can be skipped when they are unnecessary.

## Tech Stack

- **Language:** Python
- **Agent Orchestration:** LangGraph
- **LLM Integration:** LangChain and ChatGroq
- **Model:** `openai/gpt-oss-120b` via Groq
- **Structured Data Validation:** Pydantic
- **External Tool Integration:** Model Context Protocol (MCP)
- **Asynchronous Execution:** Python `asyncio`
- **Testing:** pytest
- **Configuration:** Environment variables and `python-dotenv`

## Project Structure

```text
MultiAgenticAi/
├── app/
│   ├── agents/
│   │   ├── supervisor_agent.py
│   │   ├── research_agent.py
│   │   ├── analyst_agent.py
│   │   ├── writer_agent.py
│   │   ├── reviewer_agent.py
│   │   └── reflection_agent.py
│   ├── mcp/
│   │   └── mcp_research_client.py
│   ├── llm/
│   │   └── groq.py
│   ├── tests/
│   ├── graph.py
│   ├── state.py
│   └── main.py
├── .env.example
├── .gitignore
└── README.md
```

*The structure above reflects the current project organization; adjust filenames if your repository differs.*

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/VikrantDubole/Agentic.git
cd Agentic
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, you can activate the environment from Command Prompt instead:

```cmd
.venv\Scripts\activate.bat
```

### 3. Install dependencies

If the repository contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

Otherwise, install the dependencies specified by your project configuration.

### 4. Configure environment variables

Create a `.env` file in the project root and configure the credentials required by your LLM provider and MCP research service.

For example:

```env
GROQ_API_KEY=your_groq_api_key
```

Add any additional variables required by your MCP server. Never commit real API keys or secrets.

### 5. Run the application

From the project root:

```bash
python -m app.main
```

Ensure your MCP research server is configured and available before running workflows that require external research.

## Running Tests

Run the test suite from the project root:

```bash
python -m pytest app/tests -v
```

Run an individual research-agent test:

```bash
python -m pytest app/tests/test_research.py -v
```

## How It Works

1. **Input:** The user provides a topic.
2. **Planning:** The supervisor determines the appropriate next step.
3. **Research:** The research agent creates focused search queries and gathers external information when needed.
4. **Analysis:** The analyst interprets the collected findings.
5. **Generation:** The writer creates a draft using the available context.
6. **Evaluation:** The reviewer assesses the draft against quality criteria.
7. **Reflection:** If the draft is rejected, the reflection agent identifies weaknesses and provides improvement guidance.
8. **Iteration:** Control returns to the supervisor for another attempt or an alternative action, subject to the configured limits.

## Learning Objectives

This project demonstrates practical implementation of:

- Multi-agent system design
- Graph-based workflow orchestration
- LLM tool integration with MCP
- Structured LLM responses with Pydantic
- Asynchronous and concurrent task execution
- Conditional state-based routing
- Feedback-driven generation and reflection
- Agent testing and workflow integration testing

## Future Improvements

- Persistent conversation and agent memory using PostgreSQL
- Streaming intermediate agent updates
- FastAPI endpoints for application integration
- Retry handling, timeouts, and robust error recovery
- Research caching and improved source evaluation
- Observability, tracing, and token-usage monitoring
- More sophisticated reviewer scoring and configurable quality criteria

## Author

**Vikrant Dubole**

M.S. Computer Science | AI/ML Engineering | Generative AI | Agentic AI

GitHub: [@VikrantDubole](https://github.com/VikrantDubole)

---

*Built as a hands-on exploration of agentic AI architecture, research automation, and iterative content generation.*