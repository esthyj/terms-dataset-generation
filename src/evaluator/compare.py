"""
N-Axis vs Naive 데이터셋 품질 비교 모듈
"""

from src.evaluator.metrics import majority_vote_judge
from src.generator.llm_client import BaseLLMClient
from src.generator.qa_generator import QAPair


def compare_naxis_vs_naive(
    llms: list[BaseLLMClient],
    naxis_pairs: list[QAPair],
    naive_pairs: list[QAPair],
    chunks_map: dict,
) -> dict:
    """
    N-Axis와 Naive 데이터셋의 품질을 LLM-as-a-Judge로 비교

    Returns:
        {
            "naxis": {"faithfulness": avg, "answer_correctness": avg, "question_clarity": avg},
            "naive": {"faithfulness": avg, "answer_correctness": avg, "question_clarity": avg},
            "delta": {"faithfulness": diff, "answer_correctness": diff, "question_clarity": diff},
        }
    """
    def evaluate_dataset(pairs: list[QAPair], label: str) -> dict:
        all_scores = {"faithfulness": [], "answer_correctness": [], "question_clarity": []}

        for i, qa in enumerate(pairs):
            chunk = chunks_map.get(qa.source_chunk_id)
            chunk_content = chunk.content if chunk else ""
            score = majority_vote_judge(llms, qa, chunk_content)

            for key in all_scores:
                if key in score and score[key] > 0:
                    all_scores[key].append(score[key])

            if (i + 1) % 10 == 0:
                print(f"  [{label}] 평가 진행: {i + 1}/{len(pairs)}")

        return {
            key: round(sum(vals) / len(vals), 2) if vals else 0
            for key, vals in all_scores.items()
        }

    print("N-Axis 데이터셋 평가 중...")
    naxis_scores = evaluate_dataset(naxis_pairs, "N-Axis")

    print("Naive 데이터셋 평가 중...")
    naive_scores = evaluate_dataset(naive_pairs, "Naive")

    delta = {
        key: round(naxis_scores.get(key, 0) - naive_scores.get(key, 0), 2)
        for key in ["faithfulness", "answer_correctness", "question_clarity"]
    }

    return {
        "naxis": naxis_scores,
        "naive": naive_scores,
        "delta": delta,
    }


def print_comparison_table(result: dict):
    """비교 결과를 테이블로 출력"""
    print("\n" + "=" * 60)
    print("N-Axis vs Naive 데이터셋 품질 비교")
    print("=" * 60)
    print(f"{'지표':<25} {'N-Axis':>8} {'Naive':>8} {'차이':>8}")
    print("-" * 60)
    for key in ["faithfulness", "answer_correctness", "question_clarity"]:
        n = result["naxis"].get(key, 0)
        v = result["naive"].get(key, 0)
        d = result["delta"].get(key, 0)
        sign = "+" if d > 0 else ""
        print(f"{key:<25} {n:>8.2f} {v:>8.2f} {sign}{d:>7.2f}")
    print("=" * 60)
