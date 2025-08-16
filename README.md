# RAG Agent for NYC House Prices

This project implements a Retrieval-Augmented Generation (RAG) agent using LangGraph. It answers questions about NYC housing prices by retrieving information from a PDF document.

## Features

- **PDF Data Ingestion**: Loads and processes text from PDF files.
- **Vector Embeddings**: Generates and stores document embeddings in a ChromaDB vector store using OpenAI.
- **Conversational Agent**: An intelligent agent built with LangGraph that uses tools to answer user queries.
- **Tool-Based Retrieval**: The agent uses a retriever tool to search the vector store for relevant information.

## Tech Stack

- Python 3.12+
- LangChain / LangGraph
- OpenAI (GPT-4o, text-embedding-3-small)
- ChromaDB for vector storage
- PyPDF for document loading

## Setup & Usage

1.  **Prerequisites**: Ensure you have Python 3.12+ and `uv` (or `pip`) installed.
2.  **Dependencies**: Install the required packages: `uv pip install -e .`
3.  **Environment**: Create a `.env` file and add your `OPENAI_API_KEY`.
4.  **Generate Embeddings**: Run `python generate_embeddings.py` to process the PDF and create the vector store.
5.  **Run Agent**: Start the conversational agent with `python main.py`.
