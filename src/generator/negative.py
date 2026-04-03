"""
Negative 케이스 생성 모듈 (Perturbation 방식)
기존 QA의 날짜/금액/조건을 약관에 없는 값으로 변형
"""

import json
import re

from src.chunker.chunker import Chunk
from src.generator.llm_client import BaseLLMClient
from src.generator.qa_generator import QAPair


NEGATIVE_ANSWER = "해당 내용을 문서에서 확인할 수 없습니다."


def build_perturbation_prompt(original_qa: QAPair, chunk: Chunk) -> str:
    return f"""다음 QA 쌍에서 질문의 핵심 조건(날짜/금액/조건)을
약관에 존재하지 않는 값으로 변형하세요.
변형 후 정답은 반드시 "{NEGATIVE_ANSWER}"이어야 합니다.

원본 질문: {original_qa.question}
원본 답변: {original_qa.answer}
약관 내용: {chunk.content[:4000]}

반드시 아래 JSON 형식으로만 출력하세요. 다른 텍스트는 포함하지 마세요.
{{"question": "...", "answer": "{NEGATIVE_ANSWER}", "evidence": ""}}
"""


def generate_negative_from_existing(
    llm: BaseLLMClient,
    original_qa: QAPair,
    chunk: Chunk,
) -> QAPair | None:
    """기존 QA를 Negative 케이스로 변형"""
    prompt = build_perturbation_prompt(original_qa, chunk)

    try:
        response = llm.generate(prompt)
        json_match = re.search(r'\{[\s\S]*\}', response)
        if not json_match:
            raise json.JSONDecodeError("No JSON found", response, 0)
        parsed = json.loads(json_match.group())
        return QAPair(
            question=parsed["question"],
            answer=NEGATIVE_ANSWER,
            evidence="",
            axis_a=original_qa.axis_a,
            axis_b="Negative",
            axis_c=original_qa.axis_c,
            source_chunk_id=original_qa.source_chunk_id,
            metadata={
                **original_qa.metadata,
                "original_question": original_qa.question,
                "generation_method": "perturbation",
            },
        )
    except (json.JSONDecodeError, KeyError) as e:
        print(f"  [오류] Negative 변형 실패: {e}")
        return None
