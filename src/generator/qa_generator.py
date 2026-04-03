"""
셀별 QA 생성 모듈
A축 × B축 × C축 프롬프트를 조합하여 QA 쌍을 생성
"""

import json
import random
import re
from dataclasses import dataclass, field

from src.chunker.chunker import Chunk
from src.config.axes import Category
from src.generator.llm_client import BaseLLMClient


@dataclass
class QAPair:
    question: str
    answer: str
    evidence: str
    axis_a: str
    axis_b: str
    axis_c: str
    source_chunk_id: str
    metadata: dict = field(default_factory=dict)


def build_generation_prompt(
    axis_a: Category,
    axis_b: Category,
    chunk: Chunk,
) -> str:
    """A축 × B축 프롬프트를 조합하여 QA 생성 프롬프트를 구성"""
    return f"""당신은 보험 도메인 전문 QA 데이터셋 생성기입니다.
아래 조건을 모두 만족하는 질문과 정답을 생성하세요.

[Axis A - 질문 내용 유형]
{axis_a.prompt}

[Axis B - 질문 케이스 유형]
{axis_b.prompt}

[약관 내용 (보험 종류: {chunk.insurance_type}, 상품명: {chunk.product_name})]
{chunk.content[:4000]}

위 조건을 모두 만족하는 질문과 정답을 생성하세요.
반드시 아래 JSON 형식으로만 출력하세요. 다른 텍스트는 포함하지 마세요.
{{"question": "...", "answer": "...", "evidence": "..."}}
"""


def generate_qa_for_cell(
    llm: BaseLLMClient,
    axis_a: Category,
    axis_b: Category,
    axis_c: Category,
    chunks: list[Chunk],
    count: int,
) -> list[QAPair]:
    """하나의 셀(a, b, c)에 대해 count개의 QA를 생성"""
    qa_pairs = []

    for i in range(count):
        chunk = random.choice(chunks) if chunks else None
        if chunk is None:
            print(f"  [경고] {axis_c.name}에 사용 가능한 청크가 없습니다.")
            continue

        prompt = build_generation_prompt(axis_a, axis_b, chunk)
        print(f"    [{axis_a.name}/{axis_b.name}/{axis_c.name}] 생성 중... ({i+1}/{count})", flush=True)

        try:
            response = llm.generate(prompt)
            # LLM 응답에서 JSON 부분만 추출 (마크다운 코드블록 등 제거)
            json_match = re.search(r'\{[\s\S]*\}', response)
            if not json_match:
                raise json.JSONDecodeError("No JSON found", response, 0)
            parsed = json.loads(json_match.group())
            qa = QAPair(
                question=parsed["question"],
                answer=parsed["answer"],
                evidence=parsed.get("evidence", ""),
                axis_a=axis_a.name,
                axis_b=axis_b.name,
                axis_c=axis_c.name,
                source_chunk_id=chunk.chunk_id,
                metadata={
                    "product_name": chunk.product_name,
                    "source_file": chunk.source_file,
                    "llm": llm.name(),
                },
            )
            qa_pairs.append(qa)
        except (json.JSONDecodeError, KeyError) as e:
            print(f"  [오류] QA 파싱 실패 (셀: {axis_a.name}/{axis_b.name}/{axis_c.name}): {e}")

    return qa_pairs
