# N-Axis Framework for Automated RAG Evaluation Dataset Generation

## 개요

본 프레임워크는 보험 도메인 특화 RAG 시스템 평가를 위한 3축 데이터셋 자동 생성 방법론이다.
세 축(A: 질문 내용 유형, B: 질문 케이스 유형, C: 보험 종류)의 Cartesian Product로 평가 셀을 구성하고,
**최소한의 인간 개입(Minimal Human Intervention)** 원칙 하에 LLM 기반 파이프라인으로 데이터셋을 생성한다.
여기서 "최소한의 인간 개입"이란 보험 도메인 전문가(보상 전문가 등의 현업)의 참여를 최소화하고,
개발자 단독으로 데이터셋 생성이 가능하도록 설계함을 의미한다.
추후, 세 축을 넘어서 N개의 Cartesian Product로 데이터셋 생성을 확장할 수 있다. 

```
전체 셀 수 = |A| × |B| × |C| = 5 × 6 × 3 = 90개
```

각 셀에서 QA 쌍을 생성하되, **각 축의 카테고리 비율에 비례하여 생성량을 조절**한다.
즉, 민원 빈도나 설계 의도에 따라 비율이 높은 카테고리일수록 더 많은 QA 쌍이 생성된다.

```
셀 (a, b, c)의 생성 개수 = N_total × P(a) × P(b) × P(c)

여기서:
  N_total = 목표 총 데이터셋 규모
  P(a)    = Axis A에서 카테고리 a의 비율 (예: 보상 가능 여부 = 0.40)
  P(b)    = Axis B에서 카테고리 b의 비율 (예: Single-hop = 0.30)
  P(c)    = Axis C에서 카테고리 c의 비율 (예: 운전자상해보험 = 0.60)

예) N_total = 2,000일 때
    셀(보상 가능 여부, Single-hop, 운전자상해보험) = 2,000 × 0.40 × 0.30 × 0.60 = 144개
    셀(청구 서류, Calculation, 하나로보험)         = 2,000 × 0.10 × 0.05 × 0.20 =   2개

총 데이터셋 규모 = Σ max(1, ⌈N_total × P(a) × P(b) × P(c)⌉)  (모든 셀에 최소 1개 보장)
```

이를 통해 실제 민원 분포와 평가 설계 의도를 데이터셋 규모에 직접 반영하며,
빈도가 높은 조합에는 통계적 신뢰도를 확보하고, 빈도가 낮은 조합에는 최소 1개 이상의 QA를 보장한다.

> A, B, C 축은 각각 독립적인 프롬프트로 제공되며, 세 프롬프트를 조합하여 셀별 QA를 생성한다.

---

## A. 질문 내용 유형 (Question Content Type)

### A-1. 카테고리 도출 방법

**Hybrid Inductive-Deductive Coding** 방식을 사용한다.

1. 제1저자가 실제 고객 민원 데이터 일부를 직접 검토하여 반복적으로 등장하는 의미 패턴을 귀납적으로 식별
2. 식별된 초기 카테고리(seed categories)를 LLM(Claude)에 예시로 제공하여 전체 민원 데이터 분류
3. 기존 카테고리에 매핑되지 않는 항목은 LLM이 플래그 처리 → 제1저자 검토 후 추가 여부 결정
4. 새로운 카테고리가 더 이상 나타나지 않을 때까지 반복 → **Taxonomic Saturation** 도달 시 확정
```python
Taxonomic Saturation
민원 1~100번  분류 → 새 카테고리 3개 추가됨
민원 101~200번 분류 → 새 카테고리 1개 추가됨
민원 201~300번 분류 → 새 카테고리 0개 추가됨  ← 여기가 Saturation
민원 301~400번 분류 → 새 카테고리 0개 추가됨
```

> 📄 **관련 논문:**
> - Strauss & Corbin (1998). *Basics of Qualitative Research.* — Open Coding 방법론 원전
> - Barnett et al. (2024). *Know Your RAG: Dataset Taxonomy and Generation Strategies.* arXiv:2411.19710 — LLM 기반 분류 체계 도출 선행 사례

### A-2. 분류 진행 방법

**LLM 기반 분류 (Primary Judge: Claude)**

```python
prompt = """
다음 보험 민원을 아래 카테고리 중 하나로 분류하세요.
카테고리 번호만 출력하세요.

1. 보상 가능 여부 문의
2. 약관 해석 및 지급 기준 문의
3. 청구 서류 문의
4. 계약 조건 및 인수 관련 문의
5. 계약 관리 및 절차 문의

민원: {complaint_text}
"""
```

### A-3. 분류 검증 방법

**2개의 독립 LLM 교차 검증 (Gemini, GPT-4o)**

- LLM-as-Judge 패러다임 적용 (Zheng et al., 2023)
- Claude(Primary Classifier)가 분류한 결과를 Gemini, GPT-4o(Validator) 2개가 독립적으로 검증
- **Cohen's Kappa는 두 검증자(Gemini, GPT-4o) 간의 일치도로 산출** (Claude 제외)
- κ ≥ 0.7: Substantial Agreement → 신뢰성 확보, 분류 결과 확정
- κ < 0.7: 분류 신뢰도 미달 → 프롬프트 수정 후 분류 재진행
- 불일치 항목 처리:

```
3개 모두 일치 (Claude = Gemini = GPT-4o)  → 그대로 사용
3개 모두 불일치 (각자 다른 카테고리)       → 데이터셋에서 제외
일부 불일치 (2개 일치, 1개 다름)           → 데이터셋에서 제외
```

> 📄 **관련 논문:**
> - Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 — LLM-as-judge 신뢰성 검증
> - Cohen (1960). *A Coefficient of Agreement for Nominal Scales.* — Cohen's Kappa 원전
> - Krippendorff (2004). *Content Analysis: An Introduction to Its Methodology.* — IAA 방법론

### A-4. 카테고리 정의 및 비율

실제 고객 민원 데이터 [N]건 분석 결과:

#### 보상 가능 여부 문의 (40%)
특정 질병·수술·사고가 보험금 지급 대상인지 묻는 질문

> 예) "아이를 낳다가 의료사고로 사망한 경우에도 일반상해사망에서 보상이 가능한가요?"

#### 약관 해석 및 지급 기준 문의 (30%)
약관 내 특정 문구·용어의 정의, 적용 범위, 지급 기준을 묻는 질문

> 예) "보복운전피해보장특약에서 '피보험자의 자동차 또는 부착물의 손해가 발생하여 수사기관 수사' 이렇게 되어있는데요. 여기에서 부착물의 정의가 궁금합니다. 예를 들어 루프백, 자전거캐리어 등 자동차에 부착한 부착물로 해석해도 될까요?"

#### 청구 서류 문의 (10%)
보험금 청구 시 필요한 서류를 묻는 질문

> 예) "혈전용해제 청구 시 추가서류 별도로 제출해야 하는지 종류는 어떻게 되는지 확인 부탁드립니다."

#### 계약 조건 및 인수 관련 문의 (10%)
기존 병력이 있는 상태에서 보험 가입 가능 여부, 고지의무 관련 질문

> 예) "간경화로 약복용 20년 정도 하고 계신데, 간편실손과 3N5 간편 상품에 고지대상에 해당하지 않을 경우 인수된 상품 가입 및 보상에 문제가 없을지 문의드립니다."

#### 계약 관리 및 절차 문의 (10%)
보험금 청구 절차, 서류 처리, 계약 변경 등 행정적 절차를 묻는 질문

> 예) "외국인등록번호 말소 후 보험금 청구 문의입니다. 현재 여행비자만 있다고 하는데, 외국인등록번호를 발급받아야만 가능한지, 그 후 번호 변경 배서해서 청구해야 하는지 필요한 서류와 절차 문의드립니다."

---

## B. 질문 케이스 유형 (Question Case Type)

### B-1. 케이스 도출 방법

**Deductive (선행연구 기반)** 방식으로 도출한다.
기존 NLP 벤치마크에서 확립된 케이스 유형을 보험 도메인에 맞게 적용하였다.

> ⚠️ **중요:** B축의 모든 케이스 유형은 실제로 약관 데이터가 있어야 정확히 판단 가능하다.
> - Single-hop / Multi-hop: 답에 필요한 청크 수는 약관 없이 알 수 없음
> - Negative: 약관에 "없다"는 것을 확인하려면 약관이 필요
> - Confusable: 유사 조항이 존재하는지 약관을 봐야 알 수 있음
> - Calculation: 계산식/표가 약관에 있는지 확인 필요
>
> 따라서 **B축 케이스 비율은 약관 데이터 기반 실측이 불가능한 상황에서
> 선행 벤치마크 기반으로 사전(a priori) 설정하며, 설계 의도를 명확히 기술한다.**

> 📄 **각 케이스별 근거 선행연구:**

| 케이스 | 근거 선행연구 |
|---|---|
| Single-hop | Rajpurkar et al. (2016). *SQuAD: 100,000+ Questions.* EMNLP 2016 |
| Multi-hop | Yang et al. (2018). *HotpotQA.* EMNLP 2018 / Trivedi et al. (2022). *MuSiQue.* TACL 2022 |
| Negative | Rajpurkar et al. (2018). *Know What You Don't Know: SQuAD 2.0.* ACL 2018 |
| Confusable | Jia & Liang (2017). *Adversarial Examples for Reading Comprehension.* EMNLP 2017 |
| Calculation | Dua et al. (2019). *DROP.* NAACL 2019 / Chen et al. (2022). *ConvFinQA.* EMNLP 2022 |
| Multi-Q | Choi et al. (2018). *QuAC.* EMNLP 2018 / Reddy et al. (2019). *CoQA.* TACL 2019 |

### B-2. 비율 설정 방법

계속해서 B 비율을 어떻게 설정할지는 고민중에 있음. 대부분 RAG 평가 데이터셋에서 평가 목적에 맞게 비율을 설정함 → ex) 어떤 논문은 대부분은 기본 RAG지만 일부만 복잡한 케이스여서 복잡한 케이스 비율을 낮췄는데, 나도 이렇게 설정하면 되는 것일까?

**약관 데이터 부재로 인해 비율을 사전(a priori) 설정한다.**
각 케이스의 비율은 선행 벤치마크를 참고하되,
**평가 목적과 보험 도메인의 특성에 따른 설계 의도**를 근거로 결정한다.

#### 참고 선행 벤치마크 비율

| 선행 벤치마크 | 구성 비율 | 참고 포인트 |
|---|---|---|
| SQuAD 2.0 (Rajpurkar et al., 2018) | Answerable 66% / Unanswerable 34% | Negative 비율 참고 |
| HotpotQA (Yang et al., 2018) | Single-hop ~44% / Multi-hop ~56% | Multi-hop 비율 참고 |
| DROP (Dua et al., 2019) | Calculation 위주 | Calculation 비율 참고 |
| Jia & Liang (2017) Adversarial | 소수 adversarial 케이스 | Confusable 비율 참고 |

#### 최종 케이스 비율 및 설계 의도

```
Single-hop  : 30%
Multi-hop   : 25%
Negative    : 20%
Confusable  : 10%
Calculation :  5%
Multi-Q     : 10%
```

**각 비율의 설계 의도:**

**Single-hop (30%) — 기본 능력 검증 우선**
RAG의 가장 기본적인 단일 청크 검색 능력을 안정적으로 측정하기 위해
가장 높은 비율을 부여한다. 통계적 신뢰도 확보를 위해 충분한 샘플이 필요하다.

**Multi-hop (25%) — 보험 도메인 현실 반영**
보험 약관은 조항 간 상호참조가 빈번하다 (예: 면책 조항 + 지급 기준 교차 참조).
따라서 HotpotQA(56%)보다는 낮되, 도메인 현실을 반영하여 높은 비율을 유지한다.

**Negative (20%) — 할루시네이션 통제 강화**
보험 도메인에서 잘못된 정보 제공은 법적 책임으로 이어질 수 있다.
SQuAD 2.0의 unanswerable 비율(34%)을 참고하되, 할루시네이션 통제의
중요성을 반영하여 20%로 설정한다.

**Confusable (10%) — 진단적 역할**
유사 담보 간 혼동은 실제 민원에서 발생하지만 빈도가 낮다.
진단적 가치는 높으나 생성 난이도가 높아 보수적으로 10%를 설정한다.
(Jia & Liang(2017) adversarial 케이스 비율 참고)

**Calculation (5%) — 특수 목적**
보험금 계산 질문은 실제로 드물게 발생하며,
DROP의 수치 계산 케이스 비중을 참고해 소수로 설정한다.
약관 내 계산식/표 존재 여부 확인 후 포함 여부 재결정 예정.

**Multi-Q (10%) — 복합 질의 처리**
한 번에 여러 질문을 하는 경우는 실제 민원에서 일부 발생하나
단순 질문 대비 빈도가 낮다. ConvQA 계열 연구 비율 참고.

> 📄 **비율 설정 관련 논문:**
> - Barnett et al. (2024). *Know Your RAG.* arXiv:2411.19710 — QA 데이터셋 구성 비율 분석
> - Lee et al. (2025). *GRADE.* Findings of EMNLP 2025 — 2D difficulty matrix 비율 설계 방법론
> - Rajpurkar et al. (2018). *SQuAD 2.0.* ACL 2018 — Unanswerable 비율 근거
> - Yang et al. (2018). *HotpotQA.* EMNLP 2018 — Multi-hop 비율 근거

#### Limitations (논문 기재 필요)

> *"Case type proportions were determined a priori due to limited availability
> of paired query-policy data at the time of dataset design.
> All six case types inherently require policy documents for precise classification:
> single-hop and multi-hop distinction depends on the number of chunks required,
> negative cases require confirming absence in the corpus,
> and confusable cases require identifying similar clauses.
> Future work should empirically validate these proportions against
> real query distributions once a sufficiently large paired corpus becomes available."*

### B-3. 케이스 정의 및 예시

#### Single-hop (30%)
하나의 약관 청크만 참조하면 답할 수 있는 질문
- 근거: SQuAD (Rajpurkar et al., 2016), TriviaQA (Joshi et al., 2017)
- 판단 기준: RAG 파이프라인에서 top-1 청크만으로 정답 생성 가능

> 예) "실손보험에서 도수치료의 연간 보장 한도는 얼마인가요?"
> → 단일 조항에서 한도 금액 확인 가능

#### Multi-hop (25%)
두 개 이상의 약관 청크를 교차 참조해야 답할 수 있는 질문
- 근거: HotpotQA (Yang et al., 2018), MuSiQue (Trivedi et al., 2022)
- 판단 기준: RAG 파이프라인에서 LLM이 "답에 필요한 청크 수 ≥ 2"로 판단

> 예) "실효 후 부활한 경우 암 진단비를 받을 수 있나요?"
> → [청크1] 실효/부활 규정 + [청크2] 암 진단비 지급 기준 교차 필요

#### Negative (20%)
약관에 존재하지 않는 내용을 묻는 질문.
정답은 항상 **"해당 내용을 문서에서 확인할 수 없습니다."** 로 일률 통일.
- 근거: SQuAD 2.0 (Rajpurkar et al., 2018)
- 생성 방법: 기존 QA의 날짜/금액/조건 등을 약관에 없는 값으로 Perturbation

```
원본 QA → 날짜/금액/조건을 약관에 없는 값으로 변형
예) 원본: "2022년 이후 가입자 갑상선 수술비 한도 300만원"
    변형: "2019년 가입자의 갑상선 수술비 한도는?" (약관에 없음)
```

> 예) "2019년 이전에 가입한 실손보험 계약자의 MRI 비급여 보장 한도는?"

#### Confusable (10%)
유사한 약관 조항, 유사 담보명, 비슷한 면책 조건 간 혼동을 유발하는 질문
- 근거: Jia & Liang (2017). *Adversarial Examples for Evaluating Reading Comprehension Systems.*
- 판단 기준: 약관 내 의미적으로 유사한 조항이 2개 이상 존재하는 경우에만 생성 가능

> 예) "특정 17대 암과 일반 암 진단비가 모두 가입된 경우, 갑상선암 진단 시 어떤 담보에서 보험금이 지급되나요?"
> → '특정암 제외 암'과 '특정 17대 암' 조항 혼동 유발

#### Calculation (5%)
보험금 계산식, 공제액 산출, 비율 적용이 필요한 질문
- 근거: DROP (Dua et al., 2019), ConvFinQA (Chen et al., 2022)
- 판단 기준: 약관 내 계산식/표가 포함된 청크가 존재하는 경우에만 생성
- **포함 여부: 실제 약관 데이터 확인 후 최종 결정**

> 예) "100만원 수술비 청구 시 80% 보상, 50만원 프랜차이즈 공제 조건이라면 보험금은?"
> → 계산: (100만원 - 50만원) × 80% = 40만원

#### Multi-Q (10%)
하나의 메시지에 여러 개의 질문을 동시에 하는 경우
- 근거: QuAC (Choi et al., 2018), CoQA (Reddy et al., 2019)

> 예) "성조숙증 진단비 청구할 때 어떤 서류가 필요한지, 그리고 부담보 기간 중 진단받았을 때도 청구 가능한지 함께 알려주세요."

---

## C. 보험 종류 (Insurance Product Type)

사내 보험 약관을 사용한다. 보험 약관이 이미 종류별로 분류되어 있으므로, 해당 약관 문서를 RAG 시스템의 참고 문서로 제공한다.

### C-1. 보험 종류 비율

실제 민원 데이터 기반으로 도출된 비율:

| 보험 종류 | 비율 |
|---|---|
| 운전자상해보험 | 60% |
| 여성 건강보험 | 20% |
| 하나로보험 | 20% |

> 📄 **관련 논문:**
> - Zhao et al. (2025). *InsQABench: Benchmarking Chinese Insurance Domain QA.* arXiv:2501.10943 — 보험 도메인 QA 분류 선행 사례
> - Beauchemin et al. (2024). *Quebec Automobile Insurance QA with RAG.* NLLP @ EMNLP 2024 — 보험 RAG 적용 사례

---

## Marginal Gain

각 축을 추가했을 때 모델 평가의 **변별력이 얼마나 향상되는지** 정량화한다.
핵심 아이디어: 축을 추가하면 카테고리별로 모델 간 성능 차이가 더 세밀하게 드러난다.
이 차이를 분산(Variance)으로 측정하여, 축 추가 전후의 분산 변화를 Marginal Gain으로 정의한다.

### 기호 정의

| 기호 | 정의 |
|---|---|
| $k$ | 평가에 사용한 RAG 모델 수 (예: GPT-4o, Claude, EXAONE = 3개) |
| $\mathcal{E}^*$ | 유효한 전체 평가 셀 집합 |
| $\mathcal{A}_n$ | $n$번째 축 (예: Axis A = 질문 내용 유형) |
| $\mathcal{E}^*_c$ | 축 $\mathcal{A}_n$의 카테고리 $c$에 해당하는 셀들의 집합 |
| $\text{acc}(M_i, e)$ | 모델 $M_i$가 셀 $e$에서 얻은 정확도 |

### 수식

$$\text{MG}(\mathcal{A}_n) = \frac{1}{|\mathcal{A}_n|} \sum_{c \in \mathcal{A}_n} \text{Var}_{i=1}^{k}\left[\bar{a}_i^c\right] - \text{Var}_{i=1}^{k}\left[\bar{a}_i\right]$$

where

$$\bar{a}_i^c = \frac{1}{|\mathcal{E}^*_c|} \sum_{e \in \mathcal{E}^*_c} \text{acc}(M_i, e), \qquad \bar{a}_i = \frac{1}{|\mathcal{E}^*|} \sum_{e \in \mathcal{E}^*} \text{acc}(M_i, e)$$

### 계산 단계

**Step 1.** 각 모델의 전체 평균 정확도 계산 (축 없이)

$$\bar{a}_i = \frac{1}{|\mathcal{E}^*|} \sum_{e \in \mathcal{E}^*} \text{acc}(M_i, e)$$

**Step 2.** 축 없을 때 모델 간 분산 계산

$$V_{\text{agg}} = \text{Var}_{i=1}^{k}\left[\bar{a}_i\right] = \frac{1}{k}\sum_{i=1}^{k}(\bar{a}_i - \mu)^2, \quad \mu = \frac{1}{k}\sum_{i=1}^{k}\bar{a}_i$$

**Step 3.** 축 추가 후 카테고리별 모델 간 분산 계산 및 평균

$$\bar{a}_i^c = \frac{1}{|\mathcal{E}^*_c|} \sum_{e \in \mathcal{E}^*_c} \text{acc}(M_i, e)$$

$$V_{\text{cond}} = \frac{1}{|\mathcal{A}_n|} \sum_{c \in \mathcal{A}_n} \text{Var}_{i=1}^{k}\left[\bar{a}_i^c\right]$$

**Step 4.** Marginal Gain 계산

$$\text{MG}(\mathcal{A}_n) = V_{\text{cond}} - V_{\text{agg}}$$

### 해석 기준

| Marginal Gain | 의미 |
|---|---|
| MG > 0 | 해당 축이 새로운 진단 정보를 추가함 → 포함 정당화 가능 |
| MG ≈ 0 | 해당 축은 추가 변별력을 제공하지 않음 → 제외 고려 |
| MG < 0 | 이론상 발생하지 않음 (오류 가능성) |

### 예상 결과 (실험 후 기입)

| 축 | Marginal Gain | 해석 |
|---|---|---|
| Axis A (질문 내용 유형) | [MG_A] | 5개 카테고리 간 성능 차이 |
| Axis B (케이스 유형) | [MG_B] | 난이도별 성능 차이 |
| Axis C (보험 종류) | [MG_C] | 상품별 성능 차이 |

---

## 데이터셋 생성 파이프라인

### 전체 구조

```
보험 약관 문서 (Axis C별 분류 완료)
        ↓
   청킹 (512 tokens, 64 overlap)
        ↓
셀별 QA 생성 (Axis A × B × C 프롬프트 조합)
        ↓
Stage 1: LLM Judge 품질 필터링 (3-LLM Majority Voting)
        ↓
최종 데이터셋
```

### 셀별 QA 생성 프롬프트 구조

```python
prompt = f"""
[Axis A - 질문 내용 유형]
{axis_a_prompt}   # 예: "보상 가능 여부를 묻는 질문을 생성하세요"

[Axis B - 질문 케이스 유형]
{axis_b_prompt}   # 예: "단일 청크만으로 답 가능한 질문을 생성하세요"

[Axis C - 참고 문서]
{policy_chunk}    # 해당 보험 종류의 약관 청크

위 조건을 모두 만족하는 질문과 정답을 생성하세요.
출력 형식: {{"question": "...", "answer": "...", "evidence": "..."}}
"""
```

### Stage 1: 3-LLM Majority Voting 품질 필터링

각 QA 쌍을 3개 LLM이 독립 채점:

| 기준 | 정의 | 임계값 |
|---|---|---|
| Groundedness | 답변이 약관 청크에서 근거를 찾을 수 있는가 | ≥ 4/5 |
| Answerability | 질문이 명확하고 모호하지 않은가 | ≥ 4/5 |
| Difficulty | 의도한 케이스 유형(B축)에 맞는가 | ≥ 4/5 |

```
3개 LLM 중 2개 이상 통과 → 유지
2개 이상 탈락 → 제거
```

> 📄 **관련 논문:**
> - Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench.* NeurIPS 2023
> - Es et al. (2024). *RAGAS.* EACL 2024 — 자동화 평가 파이프라인
> - Zhu et al. (2025). *RAGEval.* ACL 2025 — 3단계 품질 필터링 방법론

### Negative 케이스 생성 (Perturbation)

```python
perturbation_prompt = """
다음 QA 쌍에서 질문의 핵심 조건(날짜/금액/조건)을
약관에 존재하지 않는 값으로 변형하세요.
변형 후 정답은 반드시 "해당 내용을 문서에서 확인할 수 없습니다"
이어야 합니다.

원본 질문: {original_q}
원본 답변: {original_a}
약관 내용: {policy_chunk}
"""
# 생성 후 실제 RAG 시스템으로 검색 → 정말로 못 찾는지 자동 검증
```

---

## 데이터셋 품질 검증: N-Axis vs. Naive 생성 비교

N-Axis Framework로 생성한 데이터셋이 단순 LLM 프롬프트로 생성한 데이터셋보다
품질 면에서 우월함을 LLM-as-a-Judge로 정량 비교한다.

### 비교 대상

| 구분 | 방법 |
|---|---|
| **N-Axis** | 본 프레임워크 (A × B × C 구조화 프롬프트 + 3-LLM 품질 필터링) |
| **Naive** | 단순 프롬프트로 동일 약관 청크에서 QA 생성 |

**Naive 생성 프롬프트:**
```python
naive_prompt = """
다음 보험 약관을 읽고 질문과 답변을 생성하세요.

약관 내용: {policy_chunk}

출력 형식: {"question": "...", "answer": "...", "evidence": "..."}
"""
```

### 평가 지표 (LLM-as-a-Judge)

3개 LLM(Claude, Gemini, GPT-4o) Majority Voting으로 각 QA 쌍을 5점 척도 채점:

| 지표 | 정의 | 선택 이유 |
|---|---|---|
| **Faithfulness** | 답변이 약관 청크에 근거하는가 | 할루시네이션 여부 측정 |
| **Answer Correctness** | 질문에 대한 답변이 정확한가 | 정답 품질 측정 |
| **Question Clarity** | 질문이 명확하고 모호하지 않은가 | 평가 도구로서의 유효성 |
| **Case Type Alignment** | 의도한 케이스 유형(B축)에 실제로 부합하는가 | N-Axis 구조화의 실효성 |

> **Case Type Alignment**는 Naive 생성에는 적용하지 않음.
> N-Axis 데이터셋에서만 B축 케이스 유형이 의도대로 생성되었는지 검증하는 지표.

### 평가 프롬프트

```python
judge_prompt = """
다음 QA 쌍을 아래 기준으로 각각 1~5점으로 평가하세요.

[약관 내용]
{policy_chunk}

[질문]
{question}

[답변]
{answer}

평가 기준:
1. Faithfulness: 답변이 위 약관 내용에만 근거하는가? (1: 근거 없음 ~ 5: 완전히 근거함)
2. Answer Correctness: 답변이 질문에 정확히 답하는가? (1: 부정확 ~ 5: 완전히 정확)
3. Question Clarity: 질문이 명확하고 모호하지 않은가? (1: 매우 모호 ~ 5: 매우 명확)

출력 형식: {"faithfulness": x, "answer_correctness": x, "question_clarity": x}
"""
```

### 예상 결과 (실험 후 기입)

| 지표 | N-Axis | Naive | 차이 |
|---|---|---|---|
| Faithfulness | [점수] | [점수] | [Δ] |
| Answer Correctness | [점수] | [점수] | [Δ] |
| Question Clarity | [점수] | [점수] | [Δ] |
| Case Type Alignment | [점수] | — | — |

> **해석:** N-Axis 데이터셋의 점수가 전반적으로 높다면,
> 구조화된 프롬프트와 품질 필터링이 단순 생성 대비 데이터 품질을 실질적으로 향상시킴을 의미한다.

> 📄 **관련 논문:**
> - Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023
> - Es et al. (2024). *RAGAS.* EACL 2024 — Faithfulness, Answer Correctness 자동 측정
> - Zhu et al. (2025). *RAGEval.* ACL 2025 — 구조화 생성 vs. 비구조화 생성 품질 비교

---

## Criteria (평가 지표)

### Retrieval 평가

| 지표 | 정의 | 적용 케이스 |
|---|---|---|
| **Recall@1** | 상위 1개 청크가 정답 근거를 포함하는 비율 | Single-hop (A) |
| **Recall@3** | 상위 3개 청크 중 정답 근거 포함 비율 | Multi-hop (B) |
| **Recall@5** | 상위 5개 청크 중 정답 근거 포함 비율 | Multi-hop (B), Multi-Q (F) |
| **Context Precision** | 검색된 청크 중 실제 답에 활용된 비율 | 전체 |
| **Context Recall** | 정답 도출에 필요한 청크가 모두 검색됐는지 | Multi-hop (B) |
| **MRR** | 첫 번째 관련 청크 순위의 역수 평균 | 전체 |

> 📄 **관련 논문:**
> - Salemi & Zamani (2024). *Evaluating Retrieval Quality in RAG.* SIGIR 2024
> - Friel et al. (2024). *RAGBench.* arXiv:2407.11005

### Generation 평가

| 지표 | 정의 | 적용 케이스 |
|---|---|---|
| **Faithfulness** | 답변의 각 claim이 검색된 청크에 근거하는지 | 전체 공통 |
| **Answer Correctness** | Gold answer와의 의미적 일치도 (LLM-as-judge) | 전체 공통 |
| **Refusal Accuracy** | Negative 질문에서 올바르게 거절하는 비율 | Negative (C) |
| **Calculation Accuracy** | 보험금 계산 결과의 정확도 (Exact Match) | Calculation (E) |
| **Completeness** | Multi-Q에서 모든 질문에 답했는지 | Multi-Q (F) |
| **Hallucination Rate** | 약관 근거 없이 답변을 생성한 비율 | 전체 (특히 C) |

> 📄 **관련 논문:**
> - Es et al. (2024). *RAGAS.* EACL 2024 — Faithfulness, Answer Relevancy 자동 측정
> - Friel et al. (2024). *RAGBench + TRACe.* arXiv:2407.11005 — Context Utilization 지표
> - Zhu et al. (2025). *RAGEval.* ACL 2025 — Completeness, Hallucination, Irrelevance 지표
> - Yu et al. (2024). *Evaluation of RAG: A Survey.* arXiv:2405.07437

### 보험 도메인 특화 지표

| 지표 | 정의 | 중요성 |
|---|---|---|
| **Clause Attribution** | 답변이 몇 조 몇 항을 근거로 했는지 추적 가능한지 | 법적 책임 소재 |
| **Temporal Consistency** | 약관 시행일/가입일 기준을 올바르게 적용했는지 | 계약 시점별 약관 차이 |
| **Refusal Rate (False Positive)** | 답 가능한 질문을 잘못 거절하는 비율 | 과도한 거절 방지 |

### 케이스별 핵심 평가 지표 요약

| 케이스 | 핵심 Retrieval 지표 | 핵심 Generation 지표 |
|---|---|---|
| A. Single-hop | Recall@1 | Answer Correctness |
| B. Multi-hop | Recall@3, Context Recall | Faithfulness |
| C. Negative | — | Refusal Accuracy, Hallucination Rate |
| D. Confusable | Context Precision | Answer Correctness |
| E. Calculation | Recall@1 | Calculation Accuracy (Exact Match) |
| F. Multi-Q | Recall@5 | Completeness |

---

## 전체 논문 참고문헌 목록

### 프레임워크 방법론
- Lee et al. (2025). *GRADE: Generating Multi-hop QA and Fine-gRAined Difficulty Matrix for RAG Evaluation.* Findings of EMNLP 2025. arXiv:2508.16994
- Barnett et al. (2024). *Know Your RAG: Dataset Taxonomy and Generation Strategies.* arXiv:2411.19710
- Zhu et al. (2025). *RAGEval: Scenario Specific RAG Evaluation Dataset Generation Framework.* ACL 2025.

### 케이스 유형 근거
- Rajpurkar et al. (2016). *SQuAD: 100,000+ Questions for Machine Comprehension.* EMNLP 2016.
- Rajpurkar et al. (2018). *Know What You Don't Know: Unanswerable Questions for SQuAD.* ACL 2018.
- Yang et al. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop QA.* EMNLP 2018.
- Trivedi et al. (2022). *MuSiQue: Multihop Questions via Single-hop Question Composition.* TACL 2022.
- Jia & Liang (2017). *Adversarial Examples for Evaluating Reading Comprehension Systems.* EMNLP 2017.
- Dua et al. (2019). *DROP: A Reading Comprehension Benchmark Requiring Discrete Reasoning.* NAACL 2019.
- Chen et al. (2022). *ConvFinQA: Exploring the Chain of Numerical Reasoning.* EMNLP 2022.
- Choi et al. (2018). *QuAC: Question Answering in Context.* EMNLP 2018.
- Reddy et al. (2019). *CoQA: A Conversational Question Answering Challenge.* TACL 2019.

### 평가 지표
- Es et al. (2024). *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* EACL 2024.
- Friel et al. (2024). *RAGBench: Explainable Benchmark for RAG Systems.* arXiv:2407.11005.
- Salemi & Zamani (2024). *Evaluating Retrieval Quality in Retrieval-Augmented Generation.* SIGIR 2024.
- Yu et al. (2024). *Evaluation of Retrieval-Augmented Generation: A Survey.* arXiv:2405.07437.
- Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023.

### 보험 도메인
- Zhao et al. (2025). *InsQABench: Benchmarking Chinese Insurance Domain QA.* arXiv:2501.10943.
- Beauchemin et al. (2024). *Quebec Automobile Insurance QA with RAG.* NLLP @ EMNLP 2024.
- Zhu et al. (2026). *INS-S1: An Industrial-Scale Insurance LLM.* arXiv:2603.14463.

### RAG 시스템
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020.
- Gao et al. (2023). *Retrieval-Augmented Generation for LLMs: A Survey.* arXiv:2312.10997.

---

## TODO (추후 기입 항목)

```
[ ] 실제 민원 데이터 건수 N 기입
[ ] Cohen's Kappa 실측값 기입
[ ] 유효 셀 수 및 유효 비율 기입
[ ] 셀당 QA 생성 개수 k 결정
[ ] 총 데이터셋 규모 기입
[ ] Calculation 케이스 포함 여부 약관 확인 후 결정
[ ] Marginal Gain 실험 결과 기입
[ ] 베이스라인 모델 성능 수치 기입
```