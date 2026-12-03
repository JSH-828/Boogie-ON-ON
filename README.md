# AI 심사위원

[![tests](https://github.com/JSH-828/Boogie-ON-ON/actions/workflows/tests.yml/badge.svg)](https://github.com/JSH-828/Boogie-ON-ON/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-red)
![AI](https://img.shields.io/badge/AI-Gemini%20%7C%20OpenAI%20%7C%20Claude-purple)

발표 PDF와 참고 PDF/TXT를 대조하고 심사기준에 맞춰 예상 질문 3개와 답변 피드백을 제공하는 Streamlit 앱입니다. Python 3.11 이상을 사용합니다.

**Boogie On & On** 팀(JSH-828, Sangmin0118, taemin040407-prog)의 2026 AI·OSS 프로젝트 동아리 결과물입니다.

| 문서 | 내용 |
|---|---|
| [프로젝트 개요](docs/01_프로젝트_개요.md) | 문제, 목표, 계획 대비 결과 |
| [팀과 협업](docs/02_팀과_협업.md) | 역할, 회의, 작업 방식 |
| [기능 명세](docs/03_기능_명세.md) · [시스템 구조](docs/04_시스템_구조.md) | 무엇을 어떻게 만들었는지 |
| [AI 검증 설계](docs/05_AI_검증_설계.md) | AI 답을 원문으로 검증하는 방법 |
| [테스트](docs/06_테스트.md) · [품질 평가](docs/07_품질_평가.md) | 테스트 74개, 평가 사례 30건, 비교 시뮬레이션 |
| [문제 해결 기록](docs/08_문제_해결_기록.md) | 개발 중 해결한 문제 |
| [활동 기록](docs/활동기록.md) | 날짜별 활동 |
| [전체 문서 목록](docs/README.md) | |

## 화면

API 키 없이 실행되는 **샘플 데모** 화면입니다.

| 자료 입력과 심사기준 | 빈틈 탐지 결과 |
|---|---|
| ![입력 화면](docs/images/01_입력화면.png) | ![빈틈 탐지](docs/images/02_빈틈탐지.png) |

| 모의 질의응답과 피드백 |
|---|
| ![모의 질의응답](docs/images/03_모의질의응답.png) |

## 핵심 특징

- **근거가 붙은 지적:** 모든 지적에 페이지와 원문 인용을 붙이고, 인용이 실제 원문에 있는지 코드가 자동 확인합니다.
- **심사기준 기반 질문:** 실제 대회 심사기준표의 항목·배점에 연결된 예상 질문 3개를 만듭니다.
- **반복 연습:** 답변 점수, 개선 답변 예시, 꼬리질문, 재답변 비교까지 한 화면에서 이어집니다.
- **AI 선택:** Gemini, OpenAI, Claude, OpenAI 호환 API 중 가진 키에 맞춰 고릅니다.
- **검증된 동작:** 자동 테스트 74개, 합성 평가 사례 30건, GitHub Actions 자동 테스트.

## 실행

프로젝트 폴더의 **`실행.bat`을 더블클릭**하면 자동으로 해당 폴더에서 앱을 실행합니다. 처음 실행하면 `.venv`를 만들고 `requirements.txt`의 패키지를 설치합니다. 패키지가 없거나 깨져 있으면(예: `charset_normalizer` 오류) 다시 설치하고, 그래도 안 되면 강제 재설치까지 자동으로 시도합니다. 사용 중에는 실행 창을 열어 두세요. 종료할 때는 실행 창에서 `Ctrl+C`를 누릅니다. 이 실행기는 현재 컴퓨터에서만 접속하도록 `127.0.0.1`에 바인딩합니다.

프로젝트 폴더의 PowerShell에서 실행합니다. 기존 `.venv`가 없다면 먼저 `python -m venv .venv`로 만듭니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

PowerShell 프롬프트가 다른 위치라면 먼저 프로젝트 폴더로 이동합니다. 아래는 예시이며, 탐색기에서 폴더 주소를 복사해 바꿔 넣으면 됩니다.

```powershell
cd "$env:USERPROFILE\OneDrive\바탕 화면\AI심사위원"
```

예전 버전에서 업데이트했다면 `실행.bat`이 새 패키지(google-genai, openai, anthropic)를 자동으로 설치합니다. 직접 설치하려면 위의 `pip install` 명령을 실행하세요. 설치 중 `charset_normalizer` 같은 패키지 오류가 나면 아래처럼 강제 재설치합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall -r requirements.txt
```

화면 왼쪽 API 설정에 **"OpenAI API 키"와 "모델: GPT-4O" 글자만 있고 "AI 제공자" 선택 칸이 없으면 예전 파일로 실행 중인 것**입니다. 새 `app.py`가 있는 폴더에서 실행했는지 확인하세요.

## AI 제공자·API 키·모델

화면 왼쪽 **API 설정**에서 사용할 AI를 고릅니다. 사람마다 가진 키에 맞춰 고르면 되고, 분석·질문·피드백·이미지 해석이 모두 같은 제공자로 요청됩니다.

| 제공자 | 기본 모델 | 목록에 있는 다른 모델 | 키 환경변수 | 키 발급 |
| --- | --- | --- | --- | --- |
| Google Gemini | `gemini-3.8-flash` | `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-pro-preview` | `GEMINI_API_KEY` (또는 `GOOGLE_API_KEY`) | [AI Studio](https://aistudio.google.com/apikey) |
| OpenAI | `gpt-5.5` | `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6-luna`, `gpt-5.4-mini` | `OPENAI_API_KEY` | [OpenAI Platform](https://platform.openai.com/api-keys) |
| Anthropic Claude | `claude-opus-5-5` | `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-fable-5-2` | `ANTHROPIC_API_KEY` | [Claude Console](https://platform.claude.com/settings/keys) |
| OpenAI 호환 API (기타) | 직접 입력 | OpenRouter, DeepSeek, Groq, LM Studio, Ollama 등 | `AI_COMPATIBLE_API_KEY` | 각 서비스 |

- **모델:** 목록에서 고르거나 **직접 입력…**을 골라 모델 ID를 적습니다. 목록은 2026년 11월 기준이며, 새 모델이 나오면 직접 입력으로 바로 쓸 수 있습니다. 모델 이름이 틀리면 "모델을 찾을 수 없습니다" 오류가 표시됩니다.
- **키:** 화면에 입력한 키가 우선이고, 비어 있으면 위 환경변수 → `.streamlit/secrets.toml` 순서로 찾습니다. 키는 JSON 기록·보고서에 저장되지 않습니다. 저장 파일에는 "OpenAI · gpt-5.5"처럼 제공자와 모델 이름만 남습니다.
- **OpenAI 호환 API:** API 주소(base URL, 예: `https://openrouter.ai/api/v1`)와 모델 ID를 입력합니다. 이 앱은 JSON 스키마 구조화 출력을 쓰므로 그 기능을 지원하는 모델이어야 하고, 이미지 해석은 이미지 입력을 지원하는 모델에서만 됩니다.
- **이미지 해석:** Gemini, OpenAI, Claude 모두 페이지 이미지를 보내 해석합니다. 고른 모델이 이미지 입력을 지원하지 않으면 요청 오류가 표시됩니다.

```toml
# .streamlit/secrets.toml (.gitignore에 포함되어 커밋되지 않습니다). 쓰는 것만 적으면 됩니다.
AI_PROVIDER = "gemini"            # 처음 선택될 제공자: gemini / openai / anthropic / compatible
GEMINI_API_KEY = "발급받은 키"
OPENAI_API_KEY = "발급받은 키"
ANTHROPIC_API_KEY = "발급받은 키"
# 선택: 제공자별 기본 모델
GEMINI_MODEL = "gemini-3.8-flash"
OPENAI_MODEL = "gpt-5.5"
ANTHROPIC_MODEL = "claude-opus-5-5"
GEMINI_THINKING_LEVEL = "low"     # Gemini 3 계열: low / medium / high
# OpenAI 호환 API를 쓸 때
AI_COMPATIBLE_BASE_URL = "https://openrouter.ai/api/v1"
AI_COMPATIBLE_API_KEY = "발급받은 키"
AI_COMPATIBLE_MODEL = "모델 ID"
```

PowerShell에서 현재 창에만 설정하려면 `$env:OPENAI_API_KEY = "발급받은 키"`처럼 실행한 뒤 앱을 시작합니다.

- **구조화 출력:** 모든 제공자에 같은 Pydantic 스키마를 보냅니다(Gemini `response_json_schema`, OpenAI `response_format` json_schema, Claude `messages.parse`). 받은 JSON을 다시 Pydantic으로 검증하고, 그 뒤 인용 위치·문구를 원문과 대조합니다.
- **Gemini 사고 수준:** Gemini 3 계열은 `GEMINI_THINKING_LEVEL`(`low`/`medium`/`high`)로 추론 깊이를 정합니다. 그 외 Gemini 모델(예: 2.5)은 temperature 0.2를 사용합니다. OpenAI·Claude는 모델 기본 설정을 씁니다.
- **데이터 취급:** 버튼을 누르면 추출 텍스트·심사기준·답변(이미지 해석 시 페이지 이미지)이 선택한 제공자로 전송됩니다. **Gemini 무료 등급 키는 입력·출력이 Google 제품 개선에 사용될 수 있으니** 민감한 자료는 유료 키를 쓰세요. OpenAI 요청에는 `store=False`를 지정합니다.

## 샘플 체험

왼쪽의 **샘플 데모 열기**는 API 키 없이 미리 작성된 분석·질문·피드백을 보여줍니다. 화면과 저장 파일에 데모임을 표시하고 유료 실행 버튼을 비활성화합니다. 데모 점수는 실제 AI 평가 결과가 아닙니다.

**샘플 발표 PDF / 샘플 참고 PDF**를 내려받아 일반 업로드 흐름에서 직접 분석할 수도 있습니다. `samples/`의 두 PDF는 같은 실험의 정확도를 90%와 80%로 다르게 적은 가상 영문 예제입니다. 이를 실제 분석할 때는 API 키와 유료 호출이 필요합니다.

## 사용 흐름

1. 발표 PDF, 참고 PDF 또는 TXT, 심사기준을 준비합니다.
2. **자료 추출·미리보기**를 누릅니다. API 키와 유료 호출이 필요하지 않습니다.
3. 스캔·이미지·그래프가 있는 PDF 페이지가 있으면 **AI 이미지 해석**을 누릅니다(선택, 문서당 1회 호출). Gemini가 페이지 이미지에서 글자·수치·그래프의 축과 값을 읽어 미리보기에 `[AI 이미지 해석]`으로 따로 표시합니다. 텍스트가 전혀 없는 스캔 PDF는 이 단계를 거쳐야 분석할 수 있습니다.
4. 추출 내용과 누락 페이지를 확인하고 확인란을 선택합니다.
5. **자료 분석 시작**을 눌러 빈틈을 확인합니다.
6. **예상 질문 3개 생성** 후 각 질문에 답변하고 피드백을 받습니다.
7. 원질문에 답변한 뒤 **꼬리질문 생성**으로 해당 답변의 근거·한계를 연습합니다. 직전 질문에 답한 뒤 다음 꼬리질문을 만들 수 있으며 원질문당 최대 2개입니다.
8. 같은 질문에 다시 답하면 현재 답변의 평가에 더해 이전 답변에서 보완된 점·남은 문제·다음 수정 방향을 받습니다.
9. **연습 기록 다운로드(JSON)**로 저장합니다. 다음 접속에서 왼쪽의 **저장한 연습 불러오기**로 복원하면 답변을 이어갈 수 있습니다. **TXT 보고서**는 읽기용입니다.

답변 작성 중 다른 연습으로 이동하려면 **초안 저장 (무료)**를 먼저 누르세요. 기본 질문·꼬리질문별로 초안을 보관하며 API 호출이나 평가 기록 추가 없이 다시 열 수 있습니다. 평가 요청에 실패한 답변도 자동으로 초안에 보관됩니다. 초안은 이번 접속 동안만 유지되고 JSON/TXT에는 포함되지 않습니다. 새로고침이나 종료 전에 미평가 초안은 별도로 복사해 두세요.

API 호출은 AI 이미지 해석·분석·질문 생성·답변 피드백·꼬리질문 생성·비교 재시도 버튼을 눌렀을 때 발생합니다. 최초 답변 평가는 1회, 재답변은 평가 1회와 변화 비교 1회, 꼬리질문 생성은 1회를 요청합니다. 답변 변화 비교가 실패해도 현재 답변의 평가를 보존하며 **답변 비교만 재시도**할 수 있습니다. 미리보기, 다운로드, 복원, 원본 페이지 표시, 데모·기존 결과 열람은 API를 호출하지 않습니다. 요청 한도(429)·서버 오류(5xx)에 대해서만 SDK가 최대 1회 재시도하며, 요청 시간 제한은 180초입니다.

## 보완된 동작

- **중복 제출 방지:** 마지막에 평가한 답변을 그대로 제출하면 API를 다시 호출하거나 기록을 추가하지 않습니다. 앞뒤 공백만 바꿔도 동일하게 처리합니다. 비교만 실패했다면 기존 평가를 보존한 채 **답변 비교만 재시도**를 사용합니다.
- **이전 비교 재시도:** 새 답변을 제출한 뒤에도 **이전 답변 기록**에서 실패한 비교를 재시도할 수 있습니다. 선택한 답변과 그 직전 답변만 비교하며 기존 평가는 다시 요청하지 않습니다.
- **연습 진행 상황:** 기본 질문과 생성된 꼬리질문 중 답변 평가를 마친 개수를 표시합니다. 꼬리질문 생성과 답변 완료를 구분하므로 마지막 질문이 미답변이면 완료로 표시하지 않습니다.
- **후속 단계 입력 여유 확보:** 추출 자료(이미지 해석 포함)와 기준표를 합쳐 300,000바이트 이하인지 유료 분석 전에 검사합니다. 질문 1개는 5,000바이트, 답변은 5,000자 및 JSON 기준 20,002바이트 이내로 제한합니다. 질문 생성에는 원문을 유지하고 이전 분석의 지적을 공간 안에서 선택적으로 넣습니다.
- **이미지·스캔·그래프 해석:** 이미지가 페이지의 10% 이상을 차지하거나, 그래프 같은 도형이 많거나, 텍스트 없이 이미지만 있는 페이지를 자동으로 골라 표시합니다. **AI 이미지 해석**을 누르면 해당 페이지만 JPEG(긴 변 1,600px 이하)로 바꿔 Gemini에 보내고, 결과를 원문 텍스트와 구분된 `visual` 필드로 저장합니다. 분석·질문·피드백은 이 해석도 근거로 쓰되, 해석에서 나온 인용은 화면과 보고서에 "AI 이미지 해석에서 인용"으로 표시합니다. 해석에는 판독 오류가 있을 수 있으므로 원본 페이지와 대조하세요. 한 번에 최대 20페이지를 처리하며, 더 있으면 버튼을 다시 눌러 이어서 해석합니다.
- **큰 자료 처리:** 한도를 넘으면 미리보기에서 분할을 안내합니다. 자동 분할·검색 기반 축약은 구현하지 않았으며 참고자료를 조용히 생략하지 않습니다. 파일 10MB/80페이지 제한과 추출 데이터 제한은 별개입니다. 한글·줄 수·메타데이터에 따라 실제 허용 분량이 달라집니다.
- **인용 오류 부분 복구:** 분석에서 근거를 확인하지 못한 지적만 제외하고 유효한 항목을 보존합니다. 검증 실패 지적이 요약에 남지 않도록 요약도 집계 문구로 교체합니다. 모두 제외됐을 때는 ‘문제 없음’이 아닌 ‘부분 결과’로 표시합니다. 추가 유료 재생성은 자동으로 하지 않습니다.
- **기존 연습 보존:** 자료나 심사기준을 바꿔도 기존 분석·제출 기록을 지우지 않습니다. 새 분석은 별도 연습으로 열리고, 이전 연습은 왼쪽의 현재 접속 기록 목록에 남습니다. 각 피드백에는 그 연습에 저장된 자료와 기준표를 사용합니다.
- **판단 상태 구분:** 인용 위치 확인과 AI 판단을 별도로 표시합니다. 수치 차이/논리 검토 필요, 추가 근거 필요를 구분하고 비교 조건과 추가로 필요한 자료를 보여줍니다. 기계적으로 수치 오류를 확정하는 기능은 아닙니다.
- **근거 나란히 보기:** 각 지적의 발표 인용과 참고 인용을 두 열에 표시합니다. **주변 문맥 보기**와 **원본 페이지도 보기**를 선택할 수 있습니다. PDF는 선택한 페이지만 제한 해상도로 렌더링하며 표시용 이미지를 API에 보내지 않습니다. 인용 위치의 시각적 하이라이트는 포함하지 않습니다.
- **꼬리질문 이력:** 꼬리질문을 만들 때 사용한 답변을 함께 저장합니다. 이후 원질문 답변을 수정해도 기존 꼬리질문이 어떤 답변에서 만들어졌는지 확인할 수 있습니다.
- **재답변 비교:** 원문 기반 현재 답변 평가와 이전 답변의 변화 비교를 별도 요청으로 수행합니다. 두 긴 답변 때문에 원문을 잘라내지 않으며, 변화 비교에서는 새로 주장한 수치가 검증된 사실이라고 단정하지 않도록 합니다.
- **저장 및 복원:** JSON에는 추출 텍스트, 기준표, 분석, 질문, 제출 답변, 피드백, 꼬리질문과 재답변 비교를 저장합니다. API 키 설정은 저장하지 않습니다. 분석에 사용한 모델명을 함께 기록해 TXT 보고서에도 표시합니다. 새 기록은 버전 2이며 기존 버전 1도 불러올 수 있습니다. 복원 시 버전·형식·인용 위치·점수 범위·꼬리질문 연결을 재검증합니다. 원본 PDF 파일과 제출하지 않은 답변 초안은 저장되지 않습니다. 복원 후 원본 페이지가 없으면 추출 텍스트를 표시합니다.

접속 세션 자체를 영구 보관하는 데이터베이스는 없습니다. 새로고침, 접속 종료, 서버 재시작 전에 JSON을 다운로드해 주세요. 복원 기록은 사용자가 수정할 수 있는 파일이며 원본 진위를 인증하는 서명 기능은 없습니다.

## 기능 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_app.py test_polish.py test_evaluate.py
```

실제 PDF 파서, Gemini·OpenAI·Claude SDK 각각의 요청 생성·구조화 출력 처리·오류 변환, Streamlit 화면 흐름과 저장/복원을 검사합니다. 스캔 PDF의 이미지 해석 요청(페이지 이미지 첨부)도 포함합니다. HTTP 응답은 모의 데이터여서 유료 API는 호출하지 않습니다. 이 테스트 결과는 AI 탐지 정확도 측정 결과가 아닙니다.

## AI 품질 평가

`eval_cases.json`에는 6가지 시나리오를 5개 주제로 구성한 합성 텍스트 사례 30개가 있습니다.

| 구성 | 개수 |
| --- | ---: |
| 정상: 일치하는 수치 | 5 |
| 정상: 조건이 다르며 직접 비교하지 않는 수치 | 5 |
| 오류: 동일 조건의 수치 불일치 | 5 |
| 오류: %와 %p 혼동 | 5 |
| 오류: 제공된 자료에서 출처 확인 불가 | 5 |
| 오류: 관찰 결과를 인과관계로 단정 | 5 |

기본 실행은 정답 위치·데이터 구조만 검사합니다. API 키가 없어도 됩니다.

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

실제 모델 평가는 사용할 제공자의 키 환경변수(예: `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`)를 설정한 뒤 아래처럼 실행합니다. `--provider`(gemini/openai/anthropic/compatible)로 제공자를 고르고, 결과 메타데이터에 제공자와 모델이 기록됩니다. **`--live`는 실제 API 호출**입니다(유료 또는 무료 한도 차감). 모델과 사고 수준은 `--model`, `--thinking`으로 바꿀 수 있고 결과 메타데이터에 기록됩니다. 30건 전체는 분석 30회, `--questions`까지 지정하면 질문 생성 30회를 추가합니다. 먼저 3건으로 확인할 수 있습니다.

```powershell
.\.venv\Scripts\python.exe evaluate.py --live --limit 3 --questions --output evaluation-results-3.jsonl
.\.venv\Scripts\python.exe evaluate.py --live --questions --output evaluation-results-30.jsonl
.\.venv\Scripts\python.exe evaluate.py --live --limit 3 --model gemini-3.6-flash --thinking medium --output evaluation-36-3.jsonl
.\.venv\Scripts\python.exe evaluate.py --live --limit 3 --provider openai --model gpt-5.5 --output evaluation-openai-3.jsonl
.\.venv\Scripts\python.exe evaluate.py --live --limit 3 --provider anthropic --output evaluation-claude-3.jsonl
```

기존 결과 파일을 덮어쓰지 않으므로 다시 실행할 때는 다른 출력 파일명을 지정합니다. 결과는 사례별로 즉시 저장되어 중간에 중단되어도 완료된 사례가 남습니다. 키는 결과에 기록하지 않습니다. 모델명, 실행 시각, 평가 데이터 및 프롬프트 해시를 함께 저장합니다.

출력의 `summary`에는 다음 자동 매칭 지표가 포함됩니다.

- `precision`: 일치 후보 지적 / 전체 지적
- `recall`: 찾은 정답 후보 / 전체 정답
- `clean_case_false_positive_rate`: 지적을 받은 정상 사례 / 정상 사례
- `failed_analyses`, `failed_question_generations`, `partial_analyses`: 호출 실패·부분 결과 수

유형·페이지·인용문의 정답 구절을 기준으로 1:1 매칭하므로 같은 오류를 여러 번 지적해도 정답 수를 늘리지 않습니다. 분모가 없으면 `null`이며, 호출 실패는 탐지 지표에서 제외하고 별도 보고합니다. 일부 실패 사례가 있는 수치를 전체 30건 성능으로 표현하지 마세요.

**자동 매칭은 최종 정확도 판정이 아닙니다.** 인용이 맞아도 설명이 틀릴 수 있고, 표현이 다른 올바른 지적이 불일치로 계산될 수도 있습니다. 결과의 `matching.human_review`에서 유효한 지적인지와 대응 정답 번호를 사람이 판정하세요. 예상 질문을 생성했다면 `question_human_review`에 아래 기준으로 각각 1~5점을 기록합니다.

| 항목 | 1점 | 3점 | 5점 |
| --- | --- | --- | --- |
| 관련성 | 자료·기준과 무관 | 일부 관련 | 구체적 주장과 심사기준에 직접 연결 |
| 날카로움 | 피상적인 확인 | 한 가지 쟁점 제기 | 중요한 근거·가정·한계를 정확히 검증 |
| 답변 가능성 | 불명확·잘못된 전제 | 보충 설명 필요 | 명확한 질문이며 근거로 답하거나 한계를 설명할 수 있음 |

가능하면 2명이 독립적으로 평가하고 불일치 항목을 검토하세요. 누락 오류도 정답 목록과 비교해 확인하고 사람 판정 후의 지표를 별도로 계산해야 합니다. 이 합성 세트는 개발용 점검 자료이며 실제 대학생 발표나 독립적인 평가 세트를 대체하지 않습니다. PDF 추출, 표·그래프, 실제 발표 질문과의 일치율은 별도로 평가해야 합니다.

### 단순 지시문과 비교

`--compare`를 지정하면 각 사례를 `structured`(앱의 상세 지시문)와 `baseline`(짧은 검토 지시문)으로 각각 실행합니다. 모델, 자료, 출력 형식, 인용 후처리는 동일합니다. 이는 프롬프트 구성의 통제 비교이며, 자유형 Gemini 앱 등 채팅 서비스 전체와의 비교는 아닙니다.

```powershell
.\.venv\Scripts\python.exe evaluate.py --live --compare --questions --limit 3 --output comparison-3.jsonl
```

두 방식이므로 호출 수가 2배입니다. 위 명령은 재시도 제외 최대 12회를 요청합니다. 결과의 `by_method`에 방식별 자동 지표가 따로 기록됩니다. 한 방식만 실행하려면 `--method baseline` 또는 `--method structured`를 지정합니다.

### 사람 판정 집계

결과 JSONL을 복사한 뒤 각 `kind: "case"` 객체를 검토합니다. **한 줄에 객체 하나**인 JSONL 형식을 유지하세요.

1. `matching.human_review`의 각 지적에 `human_is_valid`를 `true`/`false`로 입력합니다.
2. 유효한 지적은 `human_expected_index`에 `expected` 배열의 **0부터 시작하는 정답 번호**를 입력합니다. 잘못된 지적은 `null`로 둡니다.
3. 누락 오류까지 확인했으면 해당 사례의 `human_case_reviewed`를 `true`로 바꿉니다. 지적이 0개인 경우에도 정상 여부와 누락을 확인한 뒤 완료 표시합니다.
4. 질문 평가는 `question_human_review`의 3개 점수를 각각 1~5 정수로 기록합니다. 미평가는 `null`로 둡니다.
5. 아래 명령으로 사람 판정을 집계합니다. API 키와 유료 호출이 필요하지 않습니다.

```powershell
.\.venv\Scripts\python.exe evaluate.py --human-review comparison-3-reviewed.jsonl
```

완료 사례만 사람 판정의 정밀도·재현율·정상 사례 오탐률에 포함합니다. 미완료·호출 실패 수를 함께 표시하며 자동 판정을 대신 사용하지 않습니다. 같은 정답에 대한 중복 지적은 한 번만 TP로 세고 나머지는 FP로 셉니다. 정답 목록에 없는 실제 오류를 발견했다면 먼저 평가 정답을 보완해야 합니다. 질문 평균에는 세 점수가 모두 있는 질문만 포함합니다. 비교 파일이면 두 방식의 지표를 나누어 출력합니다.

## 현재 범위

PPT/PPTX는 PDF로 내보내야 합니다. 스캔·이미지·그래프는 'AI 이미지 해석'으로 텍스트화해 분석하며, 그래프 수치는 눈금을 읽어 추정한 값일 수 있습니다. TXT 참고자료와 PDF가 아닌 이미지 파일(PNG/JPG) 업로드는 지원하지 않습니다. 인용 위치 검증은 문구가 해당 페이지에 존재하는지를 확인하며, AI 판단의 사실성까지 보장하지 않습니다.
