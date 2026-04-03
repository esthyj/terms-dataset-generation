"""
RAG 평가 지표 모듈
Retrieval 및 Generation 평가 지표 계산
"""

import json
import re

from src.generator.llm_client import BaseLLMClient
from src.generator.qa_generator import QAPair


# ── Retrieval 평가 지표 ──

def recall_at_k(relevant_chunk_ids: list[str], retrieved_chunk_ids: list[str], k: int) -> float:
    """Recall@K: 상위 k개 청크 중 정답 근거를 포함하는 비율"""
    top_k = retrieved_chunk_ids[:k]
    hits = sum(1 for cid in relevant_chunk_ids if cid in top_k)
    return hits / len(relevant_chunk_ids) if relevant_chunk_ids else 0.0


def context_precision(relevant_chunk_ids: list[str], retrieved_chunk_ids: list[str]) -> float:
    """Context Precision: 검색된 청크 중 실제 답에 활용된 비율"""
    if not retrieved_chunk_ids:
        return 0.0
    hits = sum(1 for cid in retrieved_chunk_ids if cid in relevant_chunk_ids)
    return hits / len(retrieved_chunk_ids)


def context_recall(relevant_chunk_ids: list[str], retrieved_chunk_ids: list[str]) -> float:
    """Context Recall: 정답 도출에 필요한 청크가 모두 검색됐는지"""
    if not relevant_chunk_ids:
        return 0.0
    hits = sum(1 for cid in relevant_chunk_ids if cid in retrieved_chunk_ids)
    return hits / len(relevant_chunk_ids)


def mrr(relevant_chunk_ids: list[str], retrieved_chunk_ids: list[str]) -> float:
    """MRR: 첫 번째 관련 청크 순위의 역수"""
    for i, cid in enumerate(retrieved_chunk_ids):
        if cid in relevant_chunk_ids:
            return 1.0 / (i + 1)
    return 0.0


# ── Generation 평가 지표 (LLM-as-a-Judge) ──

def build_judge_prompt(qa: QAPair, chunk_content: str) -> str:
    return f"""다음 QA 쌍을 아래 기준으로 각각 1~5점으로 평가하세요.

[약관 내용]
{chunk_content[:4000]}

[질문]
{qa.question}

[답변]
{qa.answer}

평가 기준:
1. Faithfulness: 답변이 위 약관 내용에만 근거하는가? (1: 근거 없음 ~ 5: 완전히 근거함)
2. Answer Correctness: 답변이 질문에 정확히 답하는가? (1: 부정확 ~ 5: 완전히 정확)
3. Question Clarity: 질문이 명확하고 모호하지 않은가? (1: 매우 모호 ~ 5: 매우 명확)

반드시 아래 JSON 형식으로만 출력하세요. 다른 텍스트는 포함하지 마세요.
{{"faithfulness": 점수, "answer_correctness": 점수, "question_clarity": 점수}}
"""


def judge_qa(
    llm: BaseLLMClient,
    qa: QAPair,
    chunk_content: str,
) -> dict | None:
    """단일 LLM으로 Generation 품질 평가"""
    prompt = build_judge_prompt(qa, chunk_content)
    try:
        response = llm.generate(prompt)
        json_match = re.search(r'\{[\s\S]*\}', response)
        if not json_match:
            raise json.JSONDecodeError("No JSON found", response, 0)
        return json.loads(json_match.group())
    except (json.JSONDecodeError, KeyError):
        return None


def majority_vote_judge(
    llms: list[BaseLLMClient],
    qa: QAPair,
    chunk_content: str,
) -> dict:
    """3-LLM Majority Voting으로 Generation 평가"""
    all_scores = []
    for llm in llms:
        score = judge_qa(llm, qa, chunk_content)
        if score:
            all_scores.append(score)

    if not all_scores:
        return {"faithfulness": 0, "answer_correctness": 0, "question_clarity": 0}

    # 평균 점수 계산
    avg = {}
    for key in ["faithfulness", "answer_correctness", "question_clarity"]:
        values = [s[key] for s in all_scores if key in s]
        avg[key] = round(sum(values) / len(values), 2) if values else 0
    return avg


# ── 케이스별 특화 지표 ──

def refusal_accuracy(qa_pairs: list[QAPair], predictions: list[str]) -> float:
    """Negative 케이스에서 올바르게 거절하는 비율"""
    refusal_keywords = ["확인할 수 없습니다", "없습니다", "해당 내용"]
    correct = 0
    total = 0
    for qa, pred in zip(qa_pairs, predictions):
        if qa.axis_b == "Negative":
            total += 1
            if any(kw in pred for kw in refusal_keywords):
                correct += 1
    return correct / total if total > 0 else 0.0


def completeness(qa_pairs: list[QAPair], predictions: list[str]) -> float:
    """Multi-Q에서 모든 질문에 답했는지"""
    # 간단한 휴리스틱: 질문 내 '?'나 '~인지' 수 vs 답변 내 문장 수
    scores = []
    for qa, pred in zip(qa_pairs, predictions):
        if qa.axis_b == "Multi-Q":
            q_count = max(1, qa.question.count("?") + qa.question.count("인지"))
            a_sentences = [s.strip() for s in pred.split(".") if len(s.strip()) > 10]
            score = min(1.0, len(a_sentences) / q_count)
            scores.append(score)
    return sum(scores) / len(scores) if scores else 0.0
