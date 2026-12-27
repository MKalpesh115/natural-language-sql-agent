# Natural Language SQL Agent

An AI-powered conversational SQL agent that allows users to upload CSV datasets and interact with their data using natural language. Built using **LangGraph, LangChain, Groq LLM, FastAPI, SQLite, and Streamlit**.

Ask questions about your data in plain English, and the agent automatically understands the database schema, generates SQL queries, executes them, and provides meaningful answers.

## Overview

Traditional data analysis often requires users to understand SQL and database structures. This project simplifies that process by introducing an AI-powered SQL agent that translates natural-language questions into database operations.

Users can upload their own CSV files, which are dynamically converted into SQLite databases. A LangGraph-based agent then uses specialized tools to inspect schemas and execute SQL queries based on user questions.

## Features

- **Dynamic CSV Ingestion:** Upload CSV files and automatically convert them into SQLite databases.
- **Dataset Isolation:** Each uploaded dataset receives a unique identifier and its own database.
- **Schema Discovery:** Automatically inspect table names, columns, data types, and database structure.
- **Natural Language to SQL:** Convert natural-language questions into executable SQL queries.
- **Agentic Workflow:** Use LangGraph to coordinate LLM reasoning, tool selection, execution, and error handling.
- **Tool Calling:** Dedicated schema inspection and SQL execution tools.
- **SQL Validation:** Validate generated SQL and restrict execution to safe, read-only queries.
- **Conversational Data Analysis:** Ask follow-up questions and explore datasets interactively.
- **FastAPI Backend:** REST API for dataset management and agent execution.
- **Streamlit Frontend:** Interactive interface for uploading datasets and asking questions.

## Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Frontend]
    B --> C[FastAPI Backend]

    C --> D[CSV Upload Service]
    D --> E[Pandas Validation]
    E --> F[SQLite Database]

    C --> G[LangGraph SQL Agent]
    G --> H[Groq LLM]

    H --> I{Tool Selection}
    I --> J[Schema Inspection Tool]
    I --> K[SQL Execution Tool]

    J --> F
    K --> L[SQL Validation]
    L --> F

    F --> M[Query Results]
    M --> G
    G --> N[Natural Language Answer]
    N --> B
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM Provider | Groq |
| LLM Integration | LangChain, LangChain-Groq |
| Agent Framework | LangGraph |
| Backend | FastAPI, Uvicorn |
| Database | SQLite |
| Data Processing | Pandas |
| SQL Validation | SQLGlot |
| Frontend | Streamlit |
| Testing | Pytest |
| Configuration | Python-dotenv |

## Agent Workflow

The application follows a tool-calling agent architecture using LangGraph.

1. **User Query:** The user asks a question about an uploaded dataset.
2. **Schema Inspection:** The agent uses the schema tool to understand available tables and columns.
3. **Query Generation:** The Groq LLM generates an appropriate SQL query based on the schema and user request.
4. **SQL Validation:** The generated query is validated to enforce read-only database access.
5. **Query Execution:** The SQL execution tool runs the validated query against the selected SQLite database.
6. **Result Processing:** Query results are passed back to the agent.
7. **Final Response:** The LLM generates a natural-language answer based on the retrieved data.

The agent can repeat the tool-calling process when additional database information is required.

## Project Structure

```text
natural-language-sql-agent/
│
├── backend/
│   ├── agent/
│   │   ├── state.py
│   │   ├── nodes.py
│   │   └── graph.py
│   │
│   ├── tools/
│   │   ├── schema_tool.py
│   │   └── sql_tool.py
│   │
│   ├── services/
│   │   └── csv_service.py
│   │
│   ├── uploads/
│   ├── main.py
│   ├── config.py
│   └── database_access.py
│
├── frontend/
│   └── app.py
│
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

*The structure above is illustrative; adjust it to match the actual repository.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/natural-language-sql-agent.git

cd natural-language-sql-agent
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv venv
venv\Scripts\activate
```

Linux / macOS:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a reference.

```env
GROQ_API_KEY=your_groq_api_key
```

Add any additional configuration variables required by your implementation.

Obtain a Groq API key from:

https://console.groq.com/keys

**Important:** Never commit your `.env` file or expose API keys publicly.

## Running the Application

The application consists of a FastAPI backend and a Streamlit frontend.

### Start the FastAPI backend

```bash
uvicorn backend.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### Start the Streamlit frontend

Open another terminal:

```bash
streamlit run frontend/app.py
```

Frontend:

`http://localhost:8501`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check backend health |
| POST | `/upload-csv` | Upload a CSV dataset |
| GET | `/datasets` | Retrieve available datasets |
| GET | `/datasets/{dataset_id}/schema` | Inspect dataset schema |
| POST | `/chat` | Ask questions using natural language |

Refer to the FastAPI Swagger documentation at `/docs` for request and response schemas.

## Example Questions

Once a CSV dataset is uploaded, users can ask questions such as:

**Basic Analysis**
- What is this dataset about?
- How many records are present?
- What are the available columns?

**Aggregation**
- What is the average value of each category?
- Which category has the highest total?
- Show the top 5 records based on a particular metric.

**Advanced SQL Analysis**
- Rank records within each category using a window function.
- Find records above the overall average.
- Compare individual performance against category averages.
- Identify the top performers in each group.
- Calculate rankings using multiple performance metrics.

The agent generates SQL dynamically according to the uploaded dataset's schema.

## SQL Safety

The application incorporates safeguards for database query execution:

- Read-only SQL execution.
- SQL parsing and validation using SQLGlot.
- Restrictions against data modification statements.
- Query result limits.
- Dataset ID validation through the backend registry.
- Controlled database access instead of allowing the LLM to select arbitrary database paths.

These safeguards help reduce the risk of unintended database modifications and unauthorized dataset access.

## Testing

Run the test suite using:

```bash
pytest -v
```

The project has been tested for:
- CSV upload and database creation.
- Schema inspection.
- SQL query validation and execution.
- LangGraph agent execution.
- Groq model integration.
- FastAPI endpoint behavior.
- Error handling and tool execution.

## Future Improvements

- Support for multiple related CSV files and relational joins.
- Advanced query optimization and reranking.
- Query visualization with charts and dashboards.
- Persistent conversational memory.
- Support for PostgreSQL and other database systems.
- User authentication and role-based dataset access.
- Deployment using Docker and cloud infrastructure.

## Author

**Kalpesh Mahadik**

B.Tech – Artificial Intelligence and Data Science

Vishwakarma Institute of Information Technology, Pune

- GitHub: https://github.com/MKalpesh115
- LinkedIn: [Add your LinkedIn profile]

---

*Built to explore Agentic AI, LLM-powered tool calling, natural-language database interaction, and intelligent data analysis.*
