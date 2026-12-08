# RAG Document Q&A Application with RAGAS Evaluation

A Retrieval-Augmented Generation (RAG) application built with **Python, Streamlit, LangChain, ChromaDB, and OpenAI**. Upload documents and ask questions about their content using an AI-powered question-answering system. The project also includes an evaluation module using **RAGAS** to assess the quality of generated answers and retrieved context.

## Features

- **Document Upload:** Supports PDF, DOCX, and TXT files.
- **Document Processing:** Splits documents into smaller chunks for efficient retrieval.
- **Vector Database:** Stores document embeddings using ChromaDB.
- **Semantic Search:** Retrieves relevant document chunks based on user questions.
- **AI-Powered Answers:** Uses OpenAI models to generate answers grounded in retrieved document content.
- **Source References:** Displays source information to help users verify answers.
- **User Feedback:** Allows users to submit feedback on generated answers.
- **RAG Evaluation:** Uses RAGAS metrics to evaluate retrieval and answer quality.
- **Evaluation Dashboard:** Displays evaluation results for a test dataset.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| LangChain | Document processing and RAG workflow |
| ChromaDB | Vector database |
| OpenAI | Embeddings and answer generation |
| RAGAS | RAG evaluation |
| Pandas | Feedback and evaluation data handling |

## Project Structure

```text
rag-document-qa/
│
├── app.py                  # Main Streamlit application
├── evaluation.py           # RAGAS evaluation logic
├── test_dataset.json       # Evaluation questions and reference answers
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── .gitignore              # Files excluded from Git
│
├── chroma_db/              # Local vector database (generated)
└── user_feedback.csv       # User feedback data (generated)
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_REPOSITORY_NAME
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Your OpenAI API Key

Create a `.env` file in the project directory:

```env
OPENAI_API_KEY=your_openai_api_key
```

Keep your `.env` file private. Do not commit API keys to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Evaluation Dataset

The `test_dataset.json` file contains questions and reference answers used to evaluate the RAG pipeline.

Example:

```json
[
  {
    "question": "What is the main topic of the document?",
    "reference": "The document explains its main subject and key concepts.",
    "relevant_chunk_ids": []
  }
]
```

Replace the example with questions and reference answers based on your own documents. Add relevant chunk IDs when available to support retrieval-level evaluation.

## RAGAS Evaluation

The evaluation module is designed to assess the RAG pipeline using metrics such as:

- **Faithfulness:** Measures whether the answer is supported by the retrieved context.
- **Answer Relevancy:** Measures how relevant the generated answer is to the question.
- **Answer Correctness:** Compares the generated answer with the reference answer.
- **Context Precision:** Evaluates the relevance of retrieved context.
- **Context Recall:** Evaluates whether relevant information was retrieved.

Evaluation results depend on the dataset, model configuration, and installed RAGAS version.

## Configuration

The application uses the following default settings:

| Setting | Value |
|---|---|
| Embedding Model | `text-embedding-3-small` |
| LLM Model | `gpt-4.1-mini` |
| Chunk Size | `1000` |
| Chunk Overlap | `200` |
| Top K Retrieval | `4` |

These values can be adjusted in `app.py`.

## Future Improvements

- Support additional document formats.
- Add conversation history and multi-turn question answering.
- Improve retrieval with reranking.
- Add more evaluation datasets and test cases.
- Deploy the application to a cloud platform.
- Improve the evaluation dashboard with visual reports.

## Security

- Store API keys in environment variables.
- Never upload `.env` files or expose API keys.
- Exclude local databases and generated files from version control when appropriate.

## License

This project is intended for educational and development purposes. Add a license file if you plan to distribute or open-source the project.
