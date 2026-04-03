"""
N-Axis Framework 축 정의 및 비율 설정
A축: 질문 내용 유형, B축: 질문 케이스 유형, C축: 보험 종류

C축은 preprocessed_files/ 내 문서 수를 기반으로 자동 생성된다.
"""

from dataclasses import dataclass


@dataclass
class Category:
    name: str
    ratio: float
    description: str
    prompt: str


# ── Axis A: 질문 내용 유형 (Hybrid Inductive-Deductive Coding) ──

AXIS_A = [
    Category(
        name="보상 가능 여부 문의",
        ratio=0.40,
        description="특정 질병·수술·사고가 보험금 지급 대상인지 묻는 질문",
        prompt="특정 질병, 수술, 사고가 보험금 지급 대상인지 묻는 '보상 가능 여부 문의' 질문을 생성하세요.",
    ),
    Category(
        name="약관 해석 및 지급 기준 문의",
        ratio=0.30,
        description="약관 내 특정 문구·용어의 정의, 적용 범위, 지급 기준을 묻는 질문",
        prompt="약관 내 특정 문구나 용어의 정의, 적용 범위, 지급 기준을 묻는 '약관 해석 및 지급 기준 문의' 질문을 생성하세요.",
    ),
    Category(
        name="청구 서류 문의",
        ratio=0.10,
        description="보험금 청구 시 필요한 서류를 묻는 질문",
        prompt="보험금 청구 시 필요한 서류를 묻는 '청구 서류 문의' 질문을 생성하세요.",
    ),
    Category(
        name="계약 조건 및 인수 관련 문의",
        ratio=0.10,
        description="기존 병력이 있는 상태에서 보험 가입 가능 여부, 고지의무 관련 질문",
        prompt="기존 병력 상태에서 보험 가입 가능 여부나 고지의무 관련 '계약 조건 및 인수 관련 문의' 질문을 생성하세요.",
    ),
    Category(
        name="계약 관리 및 절차 문의",
        ratio=0.10,
        description="보험금 청구 절차, 서류 처리, 계약 변경 등 행정적 절차를 묻는 질문",
        prompt="보험금 청구 절차, 서류 처리, 계약 변경 등 행정적 절차를 묻는 '계약 관리 및 절차 문의' 질문을 생성하세요.",
    ),
]


# ── Axis B: 질문 케이스 유형 (Deductive, 선행연구 기반) ──

AXIS_B = [
    Category(
        name="Single-hop",
        ratio=0.30,
        description="하나의 약관 청크만 참조하면 답할 수 있는 질문",
        prompt="하나의 약관 청크만 참조하면 답할 수 있는 Single-hop 질문을 생성하세요.",
    ),
    Category(
        name="Multi-hop",
        ratio=0.25,
        description="두 개 이상의 약관 청크를 교차 참조해야 답할 수 있는 질문",
        prompt="두 개 이상의 약관 청크를 교차 참조해야 답할 수 있는 Multi-hop 질문을 생성하세요.",
    ),
    Category(
        name="Negative",
        ratio=0.20,
        description="약관에 존재하지 않는 내용을 묻는 질문",
        prompt="약관에 존재하지 않는 내용을 묻는 Negative 질문을 생성하세요. 정답은 반드시 '해당 내용을 문서에서 확인할 수 없습니다.'여야 합니다.",
    ),
    Category(
        name="Confusable",
        ratio=0.10,
        description="유사한 약관 조항, 유사 담보명, 비슷한 면책 조건 간 혼동을 유발하는 질문",
        prompt="유사한 약관 조항이나 담보명 간 혼동을 유발하는 Confusable 질문을 생성하세요.",
    ),
    Category(
        name="Calculation",
        ratio=0.05,
        description="보험금 계산식, 공제액 산출, 비율 적용이 필요한 질문",
        prompt="보험금 계산식이나 공제액 산출, 비율 적용이 필요한 Calculation 질문을 생성하세요.",
    ),
    Category(
        name="Multi-Q",
        ratio=0.10,
        description="하나의 메시지에 여러 개의 질문을 동시에 하는 경우",
        prompt="하나의 메시지에 여러 개의 질문을 동시에 포함하는 Multi-Q 질문을 생성하세요.",
    ),
]


# ── Axis C: 보험 종류 (preprocessed_files에서 자동 생성) ──
# build_axis_c()를 호출하여 문서 수 기반으로 동적 생성

def build_axis_c(chunks_by_type: dict[str, list]) -> list[Category]:
    """
    로드된 문서의 보험 종류별 개수로 C축 비율을 자동 계산.

    Args:
        chunks_by_type: {보험종류: [Chunk, ...]} (chunker.load_preprocessed_chunks의 반환값)

    Returns:
        C축 Category 리스트 (비율 = 해당 보험 종류 문서 수 / 전체 문서 수)
    """
    total_docs = sum(len(chunks) for chunks in chunks_by_type.values())
    if total_docs == 0:
        raise ValueError("preprocessed_files에 문서가 없습니다.")

    axis_c = []
    for insurance_type, chunks in sorted(chunks_by_type.items(), key=lambda x: -len(x[1])):
        ratio = len(chunks) / total_docs
        axis_c.append(Category(
            name=insurance_type,
            ratio=ratio,
            description=f"{insurance_type} 관련 약관 ({len(chunks)}개 문서)",
            prompt=f"{insurance_type} 약관을 참고하여 질문을 생성하세요.",
        ))

    return axis_c


def validate_ratios(axis_c: list[Category]):
    """각 축의 비율 합이 1.0인지 검증"""
    for axis_name, axis in [("A", AXIS_A), ("B", AXIS_B), ("C", axis_c)]:
        total = sum(c.ratio for c in axis)
        assert abs(total - 1.0) < 1e-6, f"Axis {axis_name} 비율 합: {total} (1.0이어야 함)"
    print("모든 축의 비율 검증 통과")


def compute_cell_counts(
    n_total: int,
    axis_c: list[Category],
) -> list[dict]:
    """각 셀별 생성 개수를 비율에 비례하여 계산"""
    cells = []
    for a in AXIS_A:
        for b in AXIS_B:
            for c in axis_c:
                raw_count = n_total * a.ratio * b.ratio * c.ratio
                count = round(raw_count)
                if count < 1:
                    continue
                cells.append({
                    "axis_a": a.name,
                    "axis_b": b.name,
                    "axis_c": c.name,
                    "count": count,
                    "raw_count": raw_count,
                })
    return cells
