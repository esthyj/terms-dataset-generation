"""
N-Axis Framework 메인 파이프라인
사전 청킹된 문서 로드 → QA 생성 → 품질 필터링 → 평가
"""

import json
import os
import random
from pathlib import Path

from src.config.axes import (
    AXIS_A, AXIS_B,
    build_axis_c, compute_cell_counts, validate_ratios,
)
from src.chunker.chunker import Chunk, load_preprocessed_chunks
from src.generator.llm_client import get_llm_clients
from src.generator.qa_generator import QAPair, generate_qa_for_cell
from src.generator.naive import generate_naive_qa
from src.validator.quality_filter import filter_dataset
from src.evaluator.compare import compare_naxis_vs_naive, print_comparison_table


def run_pipeline(
    docs_dir: str,
    n_total: int = 100,
    use_mock: bool = True,
    output_dir: str = "output",
    seed: int = 42,
):
    """
    전체 파이프라인 실행

    Args:
        docs_dir: 사전 청킹된 약관 문서 디렉토리 경로 (preprocessed_files/)
        n_total: 목표 총 데이터셋 규모
        use_mock: True이면 Mock LLM 사용 (API 키 불필요)
        output_dir: 결과 저장 디렉토리
        seed: 랜덤 시드
    """
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    # ── Step 0: 사전 청킹된 문서 로드 ──
    print("=" * 60)
    print("N-Axis Framework 파이프라인 시작")
    print("=" * 60)

    print(f"\n사전 청킹된 문서 로드: {docs_dir}")
    chunks_by_type = load_preprocessed_chunks(docs_dir)

    total_docs = sum(len(c) for c in chunks_by_type.values())
    print(f"  총 문서 수: {total_docs}")
    for itype, chunks in chunks_by_type.items():
        print(f"  {itype}: {len(chunks)}개 문서 ({len(chunks)/total_docs*100:.0f}%)")

    # ── Step 1: C축 자동 생성 및 비율 검증 ──
    axis_c = build_axis_c(chunks_by_type)
    print(f"\nC축 자동 생성 완료 ({len(axis_c)}개 보험 종류):")
    for c in axis_c:
        print(f"  {c.name}: {c.ratio*100:.0f}%")

    validate_ratios(axis_c)

    # ── Step 2: LLM 클라이언트 초기화 ──
    mode = "Mock" if use_mock else "실제 API"
    print(f"\nLLM 모드: {mode}")
    clients = get_llm_clients(use_mock=use_mock)
    primary_llm = clients["primary"]
    all_llms = [clients["primary"], clients["validator_1"], clients["validator_2"]]

    # 청크 ID → Chunk 매핑
    chunks_map: dict[str, Chunk] = {}
    for chunks in chunks_by_type.values():
        for chunk in chunks:
            chunks_map[chunk.chunk_id] = chunk

    # ── Step 3: 셀별 QA 생성 (N-Axis) ──
    cells = compute_cell_counts(n_total, axis_c)
    print(f"\n셀별 QA 생성 시작 (N_total={n_total})")
    print(f"  전체 셀 수: {len(cells)}개")
    print(f"  예상 총 QA 수: {sum(c['count'] for c in cells)}개")

    naxis_pairs: list[QAPair] = []
    for cell in cells:
        a = next(cat for cat in AXIS_A if cat.name == cell["axis_a"])
        b = next(cat for cat in AXIS_B if cat.name == cell["axis_b"])
        c = next(cat for cat in axis_c if cat.name == cell["axis_c"])

        available_chunks = chunks_by_type.get(c.name, [])
        if not available_chunks:
            continue

        pairs = generate_qa_for_cell(
            llm=primary_llm,
            axis_a=a,
            axis_b=b,
            axis_c=c,
            chunks=available_chunks,
            count=cell["count"],
        )
        naxis_pairs.extend(pairs)

    print(f"  N-Axis QA 생성 완료: {len(naxis_pairs)}개")

    # ── Step 4: Naive 베이스라인 QA 생성 ──
    print(f"\nNaive 베이스라인 QA 생성 시작")
    naive_pairs: list[QAPair] = []
    all_chunks = [c for chunks in chunks_by_type.values() for c in chunks]

    naive_count = min(len(naxis_pairs), len(all_chunks))
    sampled_chunks = random.sample(all_chunks, naive_count) if len(all_chunks) >= naive_count else all_chunks

    for chunk in sampled_chunks:
        qa = generate_naive_qa(primary_llm, chunk)
        if qa:
            naive_pairs.append(qa)

    print(f"  Naive QA 생성 완료: {len(naive_pairs)}개")

    # ── Step 5: 3-LLM 품질 필터링 ──
    print(f"\n3-LLM Majority Voting 품질 필터링 시작")
    passed, rejected = filter_dataset(all_llms, naxis_pairs, chunks_map)
    print(f"  통과: {len(passed)}개, 탈락: {len(rejected)}개")
    print(f"  통과율: {len(passed)/len(naxis_pairs)*100:.1f}%" if naxis_pairs else "  QA 없음")

    # ── Step 6: N-Axis vs Naive 비교 평가 ──
    print(f"\nN-Axis vs Naive 비교 평가 시작")
    comparison = compare_naxis_vs_naive(all_llms, passed, naive_pairs, chunks_map)
    print_comparison_table(comparison)

    # ── Step 7: 결과 저장 ──
    output_path = Path(output_dir)

    def qa_to_dict(qa: QAPair) -> dict:
        return {
            "question": qa.question,
            "answer": qa.answer,
            "evidence": qa.evidence,
            "axis_a": qa.axis_a,
            "axis_b": qa.axis_b,
            "axis_c": qa.axis_c,
            "source_chunk_id": qa.source_chunk_id,
            "metadata": qa.metadata,
        }

    # N-Axis 데이터셋 저장
    naxis_output = [qa_to_dict(qa) for qa in passed]
    with open(output_path / "naxis_dataset.json", "w", encoding="utf-8") as f:
        json.dump(naxis_output, f, ensure_ascii=False, indent=2)

    # Naive 데이터셋 저장
    naive_output = [qa_to_dict(qa) for qa in naive_pairs]
    with open(output_path / "naive_dataset.json", "w", encoding="utf-8") as f:
        json.dump(naive_output, f, ensure_ascii=False, indent=2)

    # 비교 결과 저장
    with open(output_path / "comparison_result.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    # 통계 요약 저장
    stats = {
        "n_total": n_total,
        "total_cells": len(cells),
        "total_docs": total_docs,
        "axis_c_distribution": {c.name: f"{c.ratio*100:.0f}%" for c in axis_c},
        "naxis_generated": len(naxis_pairs),
        "naxis_passed": len(passed),
        "naxis_rejected": len(rejected),
        "naive_generated": len(naive_pairs),
        "pass_rate": round(len(passed) / len(naxis_pairs) * 100, 1) if naxis_pairs else 0,
        "comparison": comparison,
        "cell_distribution": {
            f"{c['axis_a']}/{c['axis_b']}/{c['axis_c']}": c["count"]
            for c in sorted(cells, key=lambda x: x["count"], reverse=True)[:10]
        },
    }
    with open(output_path / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n결과 저장 완료: {output_path}")
    print(f"  - naxis_dataset.json ({len(passed)}개 QA)")
    print(f"  - naive_dataset.json ({len(naive_pairs)}개 QA)")
    print(f"  - comparison_result.json")
    print(f"  - stats.json")

    print("\n" + "=" * 60)
    print("파이프라인 완료")
    print("=" * 60)

    return stats


if __name__ == "__main__":
    docs_dir = os.path.join(os.path.dirname(__file__), "..", "preprocessed_files")
    run_pipeline(
        docs_dir=docs_dir,
        n_total=100,
        use_mock=True,
        output_dir=os.path.join(os.path.dirname(__file__), "..", "output"),
    )
