
# evaluation.py

import asyncio
import os

from openai import AsyncOpenAI, OpenAI

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    AnswerCorrectness,
    ContextPrecision,
    ContextRecall,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TOP_K = 4
EVALUATION_MODEL = "gpt-4.1-mini"
EVALUATION_EMBEDDING_MODEL = "text-embedding-3-small"


# --------------------------------------------------
# EVALUATION MODELS
# --------------------------------------------------

def get_evaluation_models():
    """
    Create the LLM and embedding model used by RAGAS.

    The LLM client is asynchronous because RAGAS uses
    async scoring.

    AnswerRelevancy embeddings use a synchronous client.
    """

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY was not found. "
            "Add it to your environment or .env file."
        )

    async_client = AsyncOpenAI(api_key=api_key)
    embedding_client = OpenAI(api_key=api_key)

    judge_llm = llm_factory(
        EVALUATION_MODEL,
        client=async_client
    )

    judge_embeddings = embedding_factory(
        "openai",
        model=EVALUATION_EMBEDDING_MODEL,
        client=embedding_client,
        interface="modern"
    )

    return judge_llm, judge_embeddings


# --------------------------------------------------
# RETRIEVAL METRICS
# --------------------------------------------------

def calculate_retrieval_metrics(
    retrieved_ids,
    relevant_ids
):
    """
    Calculate Precision@K and Recall@K using
    manually labelled relevant chunk IDs.
    """

    if not relevant_ids:
        return {
            "precision_at_k": None,
            "recall_at_k": None
        }

    retrieved_set = set(retrieved_ids)
    relevant_set = set(relevant_ids)

    relevant_retrieved = (
        retrieved_set.intersection(relevant_set)
    )

    precision = (
        len(relevant_retrieved) / len(retrieved_ids)
        if retrieved_ids else 0.0
    )

    recall = (
        len(relevant_retrieved) / len(relevant_set)
        if relevant_set else 0.0
    )

    return {
        "precision_at_k": precision,
        "recall_at_k": recall
    }


# --------------------------------------------------
# CREATE RAGAS METRICS
# --------------------------------------------------

def create_ragas_metrics(
    judge_llm,
    judge_embeddings
):
    """
    Create metric objects once and reuse them
    across all test questions.
    """

    return {
        "faithfulness": Faithfulness(
            llm=judge_llm
        ),

        "answer_relevancy": AnswerRelevancy(
            llm=judge_llm,
            embeddings=judge_embeddings
        ),

        "answer_correctness": AnswerCorrectness(
            llm=judge_llm,
            embeddings=judge_embeddings
        ),

        "context_precision": ContextPrecision(
            llm=judge_llm
        ),

        "context_recall": ContextRecall(
            llm=judge_llm
        )
    }


# --------------------------------------------------
# EVALUATE ONE QUESTION
# --------------------------------------------------

async def evaluate_with_ragas(
    question,
    answer,
    contexts,
    reference,
    metrics
):
    """
    Run all RAGAS metrics for one question.
    """

    results = {}

    if not contexts:
        return {
            metric_name: None
            for metric_name in metrics
        }

    metric_inputs = {
        "faithfulness": {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts
        },

        "answer_relevancy": {
            "user_input": question,
            "response": answer
        },

        "answer_correctness": {
            "user_input": question,
            "response": answer,
            "reference": reference
        },

        "context_precision": {
            "user_input": question,
            "retrieved_contexts": contexts,
            "reference": reference
        },

        "context_recall": {
            "user_input": question,
            "retrieved_contexts": contexts,
            "reference": reference
        }
    }

    for metric_name, metric in metrics.items():

        try:
            result = await metric.ascore(
                **metric_inputs[metric_name]
            )

            results[metric_name] = result.value

        except Exception as error:
            print(
                f"Error calculating {metric_name}: {error}"
            )

            results[metric_name] = None

    return results


# --------------------------------------------------
# COMPLETE DATASET EVALUATION
# --------------------------------------------------

async def run_evaluation(
    vector_store,
    test_dataset,
    answer_generator=None
):
    """
    Evaluate every question in the test dataset.

    Each test item should contain:
        question
        reference
        relevant_chunk_ids (optional)

    The same retrieved documents are passed to
    generate_answer() and used for evaluation.
    """

    if answer_generator is None:
        # Import here to avoid a top-level circular import.
        from app import generate_answer
        answer_generator = generate_answer

    judge_llm, judge_embeddings = get_evaluation_models()

    metrics = create_ragas_metrics(
        judge_llm,
        judge_embeddings
    )

    all_results = []

    for index, test in enumerate(test_dataset, start=1):

        question = test["question"]
        reference = test["reference"]

        print(
            f"Evaluating question {index}/{len(test_dataset)}"
        )

        try:
            # Retrieve documents only once.
            retrieved = vector_store.similarity_search_with_relevance_scores(
                question,
                k=TOP_K
            )

            # Extract the retrieved documents.
            retrieved_docs = [
                document
                for document, score in retrieved
            ]

            contexts = [
                document.page_content
                for document in retrieved_docs
            ]

            retrieved_ids = [
                document.metadata.get("chunk_id")
                for document in retrieved_docs
                if document.metadata.get("chunk_id")
            ]

            # Generate the answer using those exact documents.
            generated = answer_generator(
                question,
                vector_store,
                retrieved_results=retrieved
            )

            answer = generated["answer"]

            # Calculate ID-based retrieval metrics.
            retrieval_scores = calculate_retrieval_metrics(
                retrieved_ids,
                test.get("relevant_chunk_ids", [])
            )

            # Calculate RAGAS metrics.
            ragas_scores = await evaluate_with_ragas(
                question=question,
                answer=answer,
                contexts=contexts,
                reference=reference,
                metrics=metrics
            )

            result = {
                "question": question,
                "reference": reference,
                "generated_answer": answer,
                "retrieved_chunks": len(contexts),
                **retrieval_scores,
                **ragas_scores
            }

        except Exception as error:

            print(
                f"Evaluation failed for question "
                f"{index}: {error}"
            )

            result = {
                "question": question,
                "reference": reference,
                "generated_answer": None,
                "retrieved_chunks": 0,
                "precision_at_k": None,
                "recall_at_k": None,
                "faithfulness": None,
                "answer_relevancy": None,
                "answer_correctness": None,
                "context_precision": None,
                "context_recall": None,
                "error": str(error)
            }

        all_results.append(result)

    return all_results


# --------------------------------------------------
# SYNCHRONOUS ENTRY POINT
# --------------------------------------------------

def evaluate_dataset(
    vector_store,
    test_dataset,
    answer_generator=None
):
    """
    Call this function from your Streamlit app.

    asyncio.run() requires that there is no
    already-running event loop in this thread.
    """

    try:
        asyncio.get_running_loop()

    except RuntimeError:
        return asyncio.run(
            run_evaluation(
                vector_store,
                test_dataset,
                answer_generator=answer_generator
            )
        )

    raise RuntimeError(
        "An event loop is already running. "
        "Use 'await run_evaluation(...)' instead."
    )
