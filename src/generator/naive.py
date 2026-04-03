"""
Naive 베이스라인 QA 생성 모듈
구조화된 프롬프트 없이 단순 프롬프트로 QA를 생성 (비교 실험용)
"""

import json
import re

from src.chunker.chunker import Chunk
from src.generator.llm_client import BaseLLMClient
from src.generator.qa_generator import QAPair


def build_naive_prompt(chunk: Chunk) -> str:
    return f"""다음 보험 약관을 읽고 질문과 답변을 생성하세요.

약관 내용: {chunk.content[:4000]}

반드시 아래 JSON 형식으로만 출력하세요. 다른 텍스트는 포함하지 마세요.
{{"question": "...", "answer": "...", "evidence": "..."}}
"""


def generate_naive_qa(
    llm: BaseLLMClient,
    chunk: Chunk,
) -> QAPair | None:
    """단순 프롬프트로 QA 생성 (Naive 베이스라인)"""
    prompt = build_naive_prompt(chunk)

    try:
        response = llm.generate(prompt)
        json_match = re.search(r'\{[\s\S]*\}', response)
        if not json_match:
            raise json.JSONDecodeError("No JSON found", response, 0)
        parsed = json.loads(json_match.group())
        return QAPair(
            question=parsed["question"],
            answer=parsed["answer"],
            evidence=parsed.get("evidence", ""),
            axis_a="N/A",
            axis_b="N/A",
            axis_c=chunk.insurance_type,
            source_chunk_id=chunk.chunk_id,
            metadata={
                "product_name": chunk.product_name,
                "source_file": chunk.source_file,
                "llm": llm.name(),
                "generation_method": "naive",
            },
        )
    except (json.JSONDecodeError, KeyError) as e:
        print(f"  [오류] Naive QA 파싱 실패: {e}")
        return None
