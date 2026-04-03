"""
N-Axis Framework 실행 스크립트

사용법:
    # Mock 모드 (API 키 불필요, 파이프라인 테스트용)
    python run.py --mock

    # 실제 API 모드 (환경변수 필요: ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY)
    python run.py --n-total 2000

    # 데이터셋 규모 조절
    python run.py --mock --n-total 50
"""

import argparse
import os
import ssl
import sys
import urllib3

from dotenv import load_dotenv

# SSL 인증서 검증 비활성화 (회사 프록시/방화벽 환경 대응)
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# .env 파일에서 API 키 로드
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

sys.path.insert(0, os.path.dirname(__file__))

from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="N-Axis RAG 평가 데이터셋 생성 프레임워크")
    parser.add_argument("--mock", action="store_true", help="Mock LLM 사용 (API 키 불필요)")
    parser.add_argument("--n-total", type=int, default=100, help="목표 총 데이터셋 규모 (기본: 100)")
    parser.add_argument("--output-dir", type=str, default="output", help="결과 저장 디렉토리")
    parser.add_argument("--docs-dir", type=str, default="preprocessed_files", help="약관 문서 디렉토리")
    parser.add_argument("--seed", type=int, default=42, help="랜덤 시드")
    args = parser.parse_args()

    # 상대 경로를 절대 경로로 변환
    base_dir = os.path.dirname(os.path.abspath(__file__))
    docs_dir = os.path.join(base_dir, args.docs_dir)
    output_dir = os.path.join(base_dir, args.output_dir)

    if not args.mock:
        missing_keys = []
        for key in ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"]:
            if not os.getenv(key):
                missing_keys.append(key)
        if missing_keys:
            print(f"[오류] 다음 환경변수가 설정되지 않았습니다: {', '.join(missing_keys)}")
            print("       --mock 플래그를 사용하여 테스트 모드로 실행하세요.")
            sys.exit(1)

    run_pipeline(
        docs_dir=docs_dir,
        n_total=args.n_total,
        use_mock=args.mock,
        output_dir=output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
