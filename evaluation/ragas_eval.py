# ---------------- RAGAS EVALUATION ----------------

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_correctness,
)

def run_ragas_evaluation(
    baseline_retriever,
    complex_query_adv,
    baseline_result,
    final_state
):

    print("Preparing evaluation dataset...")

    ground_truth_answer_adv = (
        "NVIDIA's 10-K lists intense competition and rapid technological change as key risks. "
        "AMD's MI300X accelerator directly competes with NVIDIA's H100."
    )

    retrieved_docs_for_baseline_adv = baseline_retriever.invoke(
        complex_query_adv
    )

    baseline_contexts = [
        [doc.page_content for doc in retrieved_docs_for_baseline_adv]
    ]

    advanced_contexts_flat = []

    for step in final_state["past_steps"]:
        advanced_contexts_flat.extend(
            [doc.page_content for doc in step["retrieved_docs"]]
        )

    advanced_contexts = [list(set(advanced_contexts_flat))]

    eval_data = {
        "question": [complex_query_adv, complex_query_adv],
        "answer": [baseline_result, final_state["final_answer"]],
        "contexts": baseline_contexts + advanced_contexts,
        "ground_truth": [
            ground_truth_answer_adv,
            ground_truth_answer_adv,
        ],
    }

    eval_dataset = Dataset.from_dict(eval_data)

    metrics = [
        context_precision,
        context_recall,
        faithfulness,
        answer_correctness,
    ]

    print("Running RAGAs evaluation...")
    result = evaluate(eval_dataset, metrics=metrics)
    print("Evaluation complete.")

    results_df = result.to_pandas()
    results_df.index = ["baseline_rag", "deep_thinking_rag"]

    print("\n--- RAGAs Evaluation Results ---")
    print(
        results_df[
            [
                "context_precision",
                "context_recall",
                "faithfulness",
                "answer_correctness",
            ]
        ].T
    )