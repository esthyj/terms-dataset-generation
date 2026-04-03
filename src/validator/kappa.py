"""
Cohen's Kappa 계산 모듈
2개의 독립 LLM 검증자 간 일치도 산출
"""

import json

from src.generator.llm_client import BaseLLMClient
from src.config.axes import AXIS_A


def build_classification_prompt(complaint_text: str) -> str:
    categories = "\n".join(
        f"{i + 1}. {cat.name}" for i, cat in enumerate(AXIS_A)
    )
    return f"""다음 보험 민원을 아래 카테고리 중 하나로 분류하세요.
카테고리 번호만 출력하세요.

{categories}

민원: {complaint_text}
"""


def classify_complaints(
    llm: BaseLLMClient,
    complaints: list[str],
) -> list[int | None]:
    """민원 목록을 분류하여 카테고리 번호 리스트 반환"""
    results = []
    for text in complaints:
        prompt = build_classification_prompt(text)
        try:
            response = llm.generate(prompt).strip()
            category = int(response)
            if 1 <= category <= len(AXIS_A):
                results.append(category)
            else:
                results.append(None)
        except (ValueError, TypeError):
            results.append(None)
    return results


def compute_cohens_kappa(
    labels_1: list[int | None],
    labels_2: list[int | None],
) -> float:
    """
    두 검증자 간 Cohen's Kappa 계산
    None은 제외하고 계산
    """
    # 유효한 쌍만 추출
    pairs = [
        (a, b) for a, b in zip(labels_1, labels_2)
        if a is not None and b is not None
    ]

    if not pairs:
        return 0.0

    n = len(pairs)
    categories = sorted(set(a for a, _ in pairs) | set(b for _, b in pairs))
    k = len(categories)
    cat_to_idx = {c: i for i, c in enumerate(categories)}

    # 혼동 행렬 생성
    confusion = [[0] * k for _ in range(k)]
    for a, b in pairs:
        confusion[cat_to_idx[a]][cat_to_idx[b]] += 1

    # 관측 일치도 (Po)
    po = sum(confusion[i][i] for i in range(k)) / n

    # 기대 일치도 (Pe)
    pe = 0.0
    for i in range(k):
        row_sum = sum(confusion[i][j] for j in range(k)) / n
        col_sum = sum(confusion[j][i] for j in range(k)) / n
        pe += row_sum * col_sum

    if pe == 1.0:
        return 1.0

    kappa = (po - pe) / (1 - pe)
    return kappa


def validate_classification(
    validator_1: BaseLLMClient,
    validator_2: BaseLLMClient,
    complaints: list[str],
    threshold: float = 0.7,
) -> dict:
    """
    2개의 독립 LLM으로 분류 검증 수행

    Returns:
        {
            "kappa": float,
            "is_reliable": bool,
            "labels_1": list,
            "labels_2": list,
            "agreement_details": dict,
        }
    """
    print(f"  검증자 1 ({validator_1.name()}) 분류 중...")
    labels_1 = classify_complaints(validator_1, complaints)

    print(f"  검증자 2 ({validator_2.name()}) 분류 중...")
    labels_2 = classify_complaints(validator_2, complaints)

    kappa = compute_cohens_kappa(labels_1, labels_2)

    # 일치/불일치 통계
    total = len(complaints)
    both_valid = sum(1 for a, b in zip(labels_1, labels_2) if a is not None and b is not None)
    agreed = sum(1 for a, b in zip(labels_1, labels_2) if a == b and a is not None)

    result = {
        "kappa": round(kappa, 4),
        "is_reliable": kappa >= threshold,
        "labels_1": labels_1,
        "labels_2": labels_2,
        "agreement_details": {
            "total": total,
            "both_valid": both_valid,
            "agreed": agreed,
            "agreement_rate": round(agreed / both_valid, 4) if both_valid > 0 else 0,
        },
    }

    print(f"  Cohen's Kappa: {result['kappa']}")
    print(f"  신뢰성 확보: {'예' if result['is_reliable'] else '아니오'} (기준: κ ≥ {threshold})")

    return result


if __name__ == "__main__":
    # 테스트: 수동 레이블로 Kappa 계산
    labels_a = [1, 2, 1, 3, 2, 1, 4, 5, 1, 2]
    labels_b = [1, 2, 1, 3, 2, 1, 4, 5, 2, 2]
    kappa = compute_cohens_kappa(labels_a, labels_b)
    print(f"테스트 Cohen's Kappa: {kappa:.4f}")
