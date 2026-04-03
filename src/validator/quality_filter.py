"""
3-LLM Majority Voting 품질 필터링
각 QA 쌍을 3개 LLM이 독립 채점하여 품질 검증
"""

import json
import re
from dataclasses import dataclass

from src.chunker.chunker import Chunk
from src.generator.llm_client import BaseLLMClient
from src.generator.qa_generator import QAPair


@dataclass
class QualityScore:
    groundedness: int  # 답변이 약관 청크에서 근거를 찾을 수 있는가 (1~5)
    answerability: int  # 질문이 명확하고 모호하지 않은가 (1~5)
    difficulty: int  # 의도한 케이스 유형(B축)에 맞는가 (1~5)
    llm_name: str


QUALITY_THRESHOLD = 4  # 각 기준별 최소 점수


def build_quality_prompt(qa: QAPair, chunk_content: str) -> str:
    return f"""당신은 보험 도메인 QA 품질 평가자입니다.
다음 QA 쌍을 아래 기준으로 각각 1~5점으로 평가하세요.

[약관 내용]
{chunk_content[:4000]}

[질문]
{qa.question}

[답변]
{qa.answer}

[의도한 케이스 유형]
{qa.axis_b}

평가 기준:
1. Groundedness: 답변이 위 약관 내용에서 근거를 찾을 수 있는가? (1: 근거 없음 ~ 5: 완전히 근거함)
2. Answerability: 질문이 명확하고 모호하지 않은가? (1: 매우 모호 ~ 5: 매우 명확)
3. Difficulty: 질문이 의도한 케이스 유형({qa.axis_b})에 맞는가? (1: 전혀 안 맞음 ~ 5: 완벽히 부합)

반드시 아래 JSON 형식으로만 출력하세요. 다른 텍스트는 포함하지 마세요.
{{"groundedness": 점수, "answerability": 점수, "difficulty": 점수}}
"""


def evaluate_quality(
    llm: BaseLLMClient,
    qa: QAPair,
    chunk_content: str,
) -> QualityScore | None:
    """단일 LLM으로 QA 품질 평가"""
    prompt = build_quality_prompt(qa, chunk_content)

    try:
        response = llm.generate(prompt)
        json_match = re.search(r'\{[\s\S]*\}', response)
        if not json_match:
            raise json.JSONDecodeError("No JSON found", response, 0)
        parsed = json.loads(json_match.group())
        return QualityScore(
            groundedness=int(parsed["groundedness"]),
            answerability=int(parsed["answerability"]),
            difficulty=int(parsed["difficulty"]),
            llm_name=llm.name(),
        )
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"  [오류] 품질 평가 파싱 실패 ({llm.name()}): {e}")
        return None


def majority_vote_filter(
    llms: list[BaseLLMClient],
    qa: QAPair,
    chunk_content: str,
) -> tuple[bool, list[QualityScore]]:
    """
    3-LLM Majority Voting으로 품질 필터링

    Returns:
        (통과 여부, 점수 목록)
    """
    scores = []
    for llm in llms:
        score = evaluate_quality(llm, qa, chunk_content)
        if score:
            scores.append(score)

    if len(scores) < 2:
        return False, scores

    # 각 LLM의 통과 여부 판정
    pass_count = 0
    for score in scores:
        if (
            score.groundedness >= QUALITY_THRESHOLD
            and score.answerability >= QUALITY_THRESHOLD
            and score.difficulty >= QUALITY_THRESHOLD
        ):
            pass_count += 1

    # 3개 중 2개 이상 통과 → 유지
    passed = pass_count >= 2
    return passed, scores


def filter_dataset(
    llms: list[BaseLLMClient],
    qa_pairs: list[QAPair],
    chunks_map: dict[str, Chunk],
) -> tuple[list[QAPair], list[QAPair]]:
    """
    전체 데이터셋에 대해 품질 필터링 수행

    Returns:
        (통과 목록, 탈락 목록)
    """
    passed = []
    rejected = []

    for i, qa in enumerate(qa_pairs):
        chunk = chunks_map.get(qa.source_chunk_id)
        chunk_content = chunk.content if chunk else ""

        is_passed, scores = majority_vote_filter(llms, qa, chunk_content)

        qa.metadata["quality_scores"] = [
            {
                "llm": s.llm_name,
                "groundedness": s.groundedness,
                "answerability": s.answerability,
                "difficulty": s.difficulty,
            }
            for s in scores
        ]

        if is_passed:
            passed.append(qa)
        else:
            rejected.append(qa)

        if (i + 1) % 10 == 0:
            print(f"  품질 필터링 진행: {i + 1}/{len(qa_pairs)} (통과: {len(passed)}, 탈락: {len(rejected)})")

    return passed, rejected
