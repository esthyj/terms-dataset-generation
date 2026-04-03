"""
LLM 클라이언트 추상화
실제 API 호출과 Mock 모드를 전환할 수 있도록 설계
"""

import json
import os
from abc import ABC, abstractmethod

import httpx


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass

    @abstractmethod
    def name(self) -> str:
        pass


class ClaudeClient(BaseLLMClient):
    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY 환경변수를 설정하세요")
        import anthropic
        self._client = anthropic.Anthropic(
            api_key=self.api_key,
            http_client=httpx.Client(verify=False),
        )

    def generate(self, prompt: str) -> str:
        message = self._client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    def name(self) -> str:
        return "Claude"


class GPTClient(BaseLLMClient):
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY 환경변수를 설정하세요")
        from openai import OpenAI
        self._client = OpenAI(
            api_key=self.api_key,
            http_client=httpx.Client(verify=False),
        )

    def generate(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
        )
        return response.choices[0].message.content

    def name(self) -> str:
        return "GPT-4o"


class GeminiClient(BaseLLMClient):
    def __init__(self):
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY 환경변수를 설정하세요")
        import google.generativeai as genai
        genai.configure(api_key=self.api_key, transport="rest")
        self._model = genai.GenerativeModel("gemini-2.5-flash")

    def generate(self, prompt: str) -> str:
        response = self._model.generate_content(prompt)
        return response.text

    def name(self) -> str:
        return "Gemini"


class MockLLMClient(BaseLLMClient):
    """API 키 없이 파이프라인 테스트용 Mock 클라이언트"""

    def __init__(self, client_name: str = "MockLLM"):
        self._name = client_name

    def generate(self, prompt: str) -> str:
        if "분류하세요" in prompt:
            return "1"

        if "평가하세요" in prompt or "채점" in prompt:
            # 품질 필터링용 (quality_filter.py)
            if "Groundedness" in prompt:
                return json.dumps({
                    "groundedness": 4,
                    "answerability": 4,
                    "difficulty": 4,
                })
            # 비교 평가용 (metrics.py)
            return json.dumps({
                "faithfulness": 4,
                "answer_correctness": 4,
                "question_clarity": 4,
            })

        if "변형하세요" in prompt:
            return json.dumps({
                "question": "[Mock] 약관에 없는 조건의 질문입니다.",
                "answer": "해당 내용을 문서에서 확인할 수 없습니다.",
                "evidence": "",
            })

        return json.dumps({
            "question": f"[Mock] {self._name}이 생성한 테스트 질문입니다.",
            "answer": f"[Mock] {self._name}이 생성한 테스트 답변입니다.",
            "evidence": "[Mock] 약관 제X조 참고",
        })

    def name(self) -> str:
        return self._name


def get_llm_clients(use_mock: bool = False) -> dict[str, BaseLLMClient]:
    """LLM 클라이언트 3개를 반환 (Primary + Validators)"""
    if use_mock:
        return {
            "primary": MockLLMClient("Claude-Mock"),
            "validator_1": MockLLMClient("GPT4o-Mock"),
            "validator_2": MockLLMClient("Gemini-Mock"),
        }

    return {
        "primary": ClaudeClient(),
        "validator_1": GeminiClient(),
        "validator_2": ClaudeClient(),
    }
