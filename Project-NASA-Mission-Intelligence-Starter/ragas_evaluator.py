from typing import Dict, List, Optional
import math
import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# RAGAS imports
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

try:
    from ragas import SingleTurnSample, EvaluationDataset
    from ragas.metrics import BleuScore, NonLLMContextPrecisionWithReference, ResponseRelevancy, Faithfulness, RougeScore
    from ragas import evaluate
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


# OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://openai.vocareum.com/v1") # As in other place noted, it is only depending on VOC keys
OPENAI_BASE_URL = "https://openai.vocareum.com/v1"

def _get_api_key(api_key: Optional[str] = None) -> Optional[str]:
    return api_key or os.getenv("OPENAI_API_KEY_VOC")
    

def evaluate_response_quality(question: str, answer: str, contexts: List[str],
                              reference: Optional[str] = None,
                              reference_contexts: Optional[List[str]] = None,
                              api_key: Optional[str] = None) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics"""
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}
    
    """TODOS 
    # TODO: Create evaluator LLM with model gpt-3.5-turbo
    # TODO: Create evaluator_embeddings with model test-embedding-3-small
    # TODO: Define an instance for each metric to evaluate
    # TODO: Evaluate the response using the metrics
    # TODO: Return the evaluation results
    """
    if not contexts:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Question is empty or not a string"}
        if not isinstance(answer, str) or not answer.strip():
            return {"error": "Answer is empty or not a string"}
        if not isinstance(contexts, list) or not contexts:
            return {"error": "No retrieved contexts to evaluate against"}
        contexts = [c for c in contexts if isinstance(c, str) and c.strip()]
        if not contexts:
            return {"error": "Retrieved contexts are empty or malformed"}

    api_key = _get_api_key(api_key)
    if not api_key:
        return {"error": "OPENAI_API_KEY_VOC is not set"}

    # Judge LLM: RAGAS uses an LLM to split the answer into claims and check
    # each one against the context (faithfulness), and to generate questions
    # back from the answer (relevancy).
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(
        model="gpt-4o-mini", api_key=api_key, base_url=OPENAI_BASE_URL, temperature=0))

    # Embeddings: relevancy compares the original question with questions
    # generated from the answer, via cosine similarity.
    evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        model="text-embedding-3-small", api_key=api_key, base_url=OPENAI_BASE_URL))

    metrics = [
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
    ]
    if reference:
        metrics += [BleuScore(), RougeScore()]
    if reference_contexts:
        metrics.append(NonLLMContextPrecisionWithReference())

    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
        reference=reference,
        reference_contexts=reference_contexts,
    )

    # Avoiding errors from RAGAS
    try:
        result = evaluate(
            dataset=EvaluationDataset(samples=[sample]),
            metrics=metrics,
            show_progress=False,
        )
    except Exception as e:
        return {"error": f"RAGAS evaluation failed: {e}"}

    # One row per sample; each metric's name is a column
    row = result.to_pandas().iloc[0]
    scores = {}
    for metric in metrics:
        value = row.get(metric.name)
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        # A metric can return NaN (e.g. the judge LLM output could not be parsed).
        # Leave it out instead of breaking the progress bars in the UI.
        if not math.isnan(value):
            scores[metric.name] = max(0.0, min(1.0, value))

    if not scores:
        return {"error": "All metrics returned NaN"}
    return scores


# if __name__ == "__main__":
#     print(evaluate_response_quality(
#         "What problem did Apollo 13 have?",
#         "An oxygen tank in the service module exploded.",
#         ["The number 2 oxygen tank in the service module failed, ending the lunar landing."],
#     ))

if __name__ == "__main__":
    q = "What problem did Apollo 13 have?"
    ctx = ["During Apollo 13, the number 2 oxygen tank in the service module failed, "
           "forcing the crew to abort the lunar landing."]

    cases = {
        "faithful + relevant (expect high/high)":
            "Apollo 13's number 2 oxygen tank in the service module failed, so the crew aborted the lunar landing.",
        "hallucinated detail (expect low faithfulness)":
            "Apollo 13's oxygen tank failed because of a meteorite strike.",
        "off-topic (expect low relevancy)":
            "The Saturn V rocket is 110 meters tall.",
    }
    for name, answer in cases.items():
        print(name, "→", evaluate_response_quality(q, answer, ctx))