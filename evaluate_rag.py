from dotenv import load_dotenv

load_dotenv()
from datasets import Dataset

from ragas import evaluate

from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

# =========================
# TEST DATA
# =========================

data = {
    "question": [
        "Do flights over 2000 need approval?"
    ],

    "answer": [
        "Yes, flights above $2000 require VP approval."
    ],

    "contexts": [[
        "Flights above $2000 require VP approval."
    ]],

    "ground_truth": [
        "Flights above $2000 require VP approval."
    ]
}

dataset = Dataset.from_dict(data)

# =========================
# EVALUATION
# =========================

result = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        context_precision,
        context_recall
    ]
)

print(result)