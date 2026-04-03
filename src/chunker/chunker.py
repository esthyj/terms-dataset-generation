"""
사전 청킹된 약관 문서 로더
preprocessed_files/ 내 각 .md 파일을 하나의 청크로 취급하며,
파일 내 메타정보(상품명)를 기반으로 보험 종류(C축)를 자동 매핑한다.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    insurance_type: str
    source_file: str
    product_name: str
    content: str
    metadata: dict = field(default_factory=dict)


# 상품명 키워드 → 보험 종류 매핑 규칙
PRODUCT_KEYWORD_MAP = {
    "운전자상해": "운전자상해보험",
    "여성": "여성 건강보험",
    "하나로": "하나로보험",
}


def parse_metadata(text: str) -> dict:
    """약관 파일 상단의 메타정보를 파싱"""
    metadata = {}
    pattern = r"-\s*\*\*(.+?)\*\*:\s*(.+)"
    for match in re.finditer(pattern, text):
        metadata[match.group(1).strip()] = match.group(2).strip()
    return metadata


def classify_insurance_type(product_name: str) -> str:
    """상품명에서 보험 종류를 자동 판별"""
    for keyword, insurance_type in PRODUCT_KEYWORD_MAP.items():
        if keyword in product_name:
            return insurance_type
    return "기타"


def extract_body(text: str) -> str:
    """메타정보를 제외한 약관 본문만 추출"""
    marker = "## 약관 내용"
    idx = text.find(marker)
    if idx != -1:
        return text[idx + len(marker):].strip()
    return text


def load_preprocessed_chunks(docs_dir: str) -> dict[str, list[Chunk]]:
    """
    preprocessed_files/ 디렉토리에서 사전 청킹된 문서를 로드.
    각 .md 파일 = 하나의 청크.
    보험 종류별로 그룹핑하여 반환.

    Returns:
        {보험종류: [Chunk, ...]}
    """
    docs_path = Path(docs_dir)
    chunks_by_type: dict[str, list[Chunk]] = {}

    md_files = sorted(docs_path.glob("*.md"))
    if not md_files:
        print(f"[경고] {docs_dir}에 .md 파일이 없습니다.")
        return chunks_by_type

    for filepath in md_files:
        text = filepath.read_text(encoding="utf-8")
        metadata = parse_metadata(text)
        product_name = metadata.get("상품명", "알 수 없음")
        insurance_type = classify_insurance_type(product_name)
        body = extract_body(text)

        chunk = Chunk(
            chunk_id=filepath.stem,  # 파일명(확장자 제외)을 ID로 사용
            insurance_type=insurance_type,
            source_file=filepath.name,
            product_name=product_name,
            content=body,
            metadata=metadata,
        )

        if insurance_type not in chunks_by_type:
            chunks_by_type[insurance_type] = []
        chunks_by_type[insurance_type].append(chunk)

    return chunks_by_type


if __name__ == "__main__":
    docs_dir = os.path.join(os.path.dirname(__file__), "..", "..", "preprocessed_files")
    chunks_by_type = load_preprocessed_chunks(docs_dir)

    print(f"총 보험 종류: {len(chunks_by_type)}개")
    total = 0
    for insurance_type, chunks in chunks_by_type.items():
        print(f"\n{insurance_type}: {len(chunks)}개 문서")
        total += len(chunks)
        for chunk in chunks:
            print(f"  - {chunk.source_file} ({chunk.product_name})")
            print(f"    본문 길이: {len(chunk.content)}자")

    print(f"\n총 문서 수: {total}개")
    for insurance_type, chunks in chunks_by_type.items():
        ratio = len(chunks) / total * 100
        print(f"  {insurance_type}: {len(chunks)}개 ({ratio:.0f}%)")
