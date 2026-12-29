"""Push the test cases into a Langfuse dataset. Run once, or after editing cases.

    python -m eval.build_langfuse_dataset
"""

import hashlib

from dotenv import load_dotenv

load_dotenv()

from app.tracing import get_langfuse
from eval.dataset_cases import all_cases

DATASET_NAME = "expert-panel-eval"


def main() -> None:
    client = get_langfuse()
    client.create_dataset(
        name=DATASET_NAME,
        description=(
            "Multi-agent routing evaluation: single-domain, cross-domain, out-of-scope "
            "and boundary-trap questions for a football / padel / animal-biology panel."
        ),
    )

    cases = all_cases()
    for case in cases:
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            # A stable id makes this an upsert. Without it every re-run appends a
            # fresh copy of every case and the dataset silently doubles.
            # The dataset name is part of the hash because Langfuse item ids are
            # unique per PROJECT, not per dataset: hashing the question alone
            # collided with the Chatbot_101 dataset, which shares a question.
            id=hashlib.sha256(f"{DATASET_NAME}:{case['question']}".encode()).hexdigest()[:32],
            input={"question": case["question"]},
            expected_output={
                "expected_domains": case["expected_domains"],
                "should_answer": case["should_answer"],
                "must_mention": case.get("must_mention", []),
                "category": case["category"],
                "allow_consult": case.get("allow_consult", False),
                "trap": case.get("trap"),
            },
            metadata={"category": case["category"]},
        )

    client.flush()
    print(f"Uploaded {len(cases)} cases to '{DATASET_NAME}':")
    for category in ("single", "cross", "out_of_scope", "trap"):
        print(f"  {category:14} {sum(1 for c in cases if c['category'] == category)}")


if __name__ == "__main__":
    main()
