"""
Marginal Gain 계산 모듈
각 축을 추가했을 때 모델 평가의 변별력이 얼마나 향상되는지 정량화
"""

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class ModelResult:
    model_name: str
    cell_id: str  # "axis_a/axis_b/axis_c"
    accuracy: float


def compute_marginal_gain(
    results: list[ModelResult],
    axis: str,
) -> float:
    """
    특정 축의 Marginal Gain 계산

    MG(A_n) = (1/|A_n|) * Σ_c Var[ā_i^c] - Var[ā_i]

    Args:
        results: 모든 모델의 셀별 결과
        axis: "axis_a", "axis_b", "axis_c" 중 하나
    """
    axis_index = {"axis_a": 0, "axis_b": 1, "axis_c": 2}[axis]

    # 모델 목록
    models = sorted(set(r.model_name for r in results))
    k = len(models)
    if k < 2:
        return 0.0

    # Step 1: 각 모델의 전체 평균 정확도
    model_scores = defaultdict(list)
    for r in results:
        model_scores[r.model_name].append(r.accuracy)
    model_avgs = {m: sum(s) / len(s) for m, s in model_scores.items()}

    # Step 2: 축 없을 때 모델 간 분산 (V_agg)
    avg_values = [model_avgs[m] for m in models]
    mu = sum(avg_values) / k
    v_agg = sum((v - mu) ** 2 for v in avg_values) / k

    # Step 3: 축 추가 후 카테고리별 모델 간 분산 평균 (V_cond)
    # 카테고리별로 그룹핑
    category_model_scores = defaultdict(lambda: defaultdict(list))
    for r in results:
        parts = r.cell_id.split("/")
        category = parts[axis_index]
        category_model_scores[category][r.model_name].append(r.accuracy)

    categories = list(category_model_scores.keys())
    if not categories:
        return 0.0

    category_variances = []
    for cat in categories:
        cat_avgs = []
        for m in models:
            scores = category_model_scores[cat].get(m, [])
            if scores:
                cat_avgs.append(sum(scores) / len(scores))
            else:
                cat_avgs.append(0.0)

        cat_mu = sum(cat_avgs) / k
        cat_var = sum((v - cat_mu) ** 2 for v in cat_avgs) / k
        category_variances.append(cat_var)

    v_cond = sum(category_variances) / len(categories)

    # Step 4: Marginal Gain
    mg = v_cond - v_agg
    return mg


def analyze_marginal_gains(results: list[ModelResult]) -> dict:
    """모든 축의 Marginal Gain을 계산하고 해석"""
    output = {}
    for axis, axis_label in [
        ("axis_a", "질문 내용 유형"),
        ("axis_b", "케이스 유형"),
        ("axis_c", "보험 종류"),
    ]:
        mg = compute_marginal_gain(results, axis)
        if mg > 0.001:
            interpretation = "해당 축이 새로운 진단 정보를 추가함 → 포함 정당화 가능"
        elif mg > -0.001:
            interpretation = "해당 축은 추가 변별력을 제공하지 않음 → 제외 고려"
        else:
            interpretation = "이론상 발생하지 않음 (오류 가능성)"

        output[axis] = {
            "label": axis_label,
            "marginal_gain": round(mg, 6),
            "interpretation": interpretation,
        }

    return output


if __name__ == "__main__":
    # 테스트 데이터: 3개 모델, 축별로 성능 차이가 나는 가상 결과
    import random
    random.seed(42)

    test_results = []
    models = ["GPT-4o", "Claude", "EXAONE"]
    a_cats = ["보상 가능 여부 문의", "약관 해석 및 지급 기준 문의", "청구 서류 문의"]
    b_cats = ["Single-hop", "Multi-hop", "Negative"]
    c_cats = ["운전자상해보험", "여성 건강보험", "하나로보험"]

    # 모델별 기본 실력 + 축별 변동 시뮬레이션
    base_acc = {"GPT-4o": 0.80, "Claude": 0.85, "EXAONE": 0.70}
    b_difficulty = {"Single-hop": 0.0, "Multi-hop": -0.10, "Negative": -0.15}

    for model in models:
        for a in a_cats:
            for b in b_cats:
                for c in c_cats:
                    acc = base_acc[model] + b_difficulty[b] + random.uniform(-0.05, 0.05)
                    acc = max(0.0, min(1.0, acc))
                    test_results.append(ModelResult(
                        model_name=model,
                        cell_id=f"{a}/{b}/{c}",
                        accuracy=acc,
                    ))

    gains = analyze_marginal_gains(test_results)
    print("Marginal Gain 분석 결과:")
    for axis, info in gains.items():
        print(f"  {info['label']} ({axis}): MG = {info['marginal_gain']}")
        print(f"    → {info['interpretation']}")
