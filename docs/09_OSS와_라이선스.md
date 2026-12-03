# 9. 사용한 오픈소스와 라이선스

[문서 목록](README.md)

모두 라이브러리로 사용하며 소스를 수정하거나 재배포하지 않습니다. 버전은 `requirements.txt`에 고정했고, 라이선스는 설치된 패키지 정보로 확인했습니다.

| 패키지 | 버전 | 라이선스 | 용도 |
|---|---|---|---|
| Streamlit | 1.67.0 | Apache-2.0 | 웹 화면 |
| pdfplumber | 0.11.10 | MIT | PDF 페이지별 텍스트 추출, 페이지 이미지 렌더링 |
| Pydantic | 2.14.3 | MIT | AI 응답 형식 정의와 검증, 저장 파일 검증 |
| httpx | 0.28.1 | BSD-3-Clause | AI SDK의 HTTP 통신 |
| google-genai | 3.6.1 | Apache-2.0 | Gemini API |
| openai | 2.54.0 | Apache-2.0 | OpenAI API, OpenAI 호환 API |
| anthropic | 2.14.0 | Apache-2.0 | Claude API |

## 사용한 AI 서비스

| 서비스 | 앱에서의 용도 |
|---|---|
| Google Gemini (기본 `gemini-3.8-flash`) | 기본 AI 제공자 |
| OpenAI (기본 `gpt-5.5`) | 선택 제공자 |
| Anthropic Claude (기본 `claude-opus-5-5`) | 선택 제공자 |
| OpenAI 호환 API | OpenRouter 등 base URL을 직접 입력 |

## 개발 과정의 AI 도구 활용

코드 수정, 테스트 작성, 문서·발표자료 정리 일부에 ChatGPT, Claude 같은 AI 도구를 보조로 썼습니다. AI 도구가 작성하거나 고친 코드는 자동 테스트 74개로 동작을 확인했습니다.

## 이 저장소의 라이선스

아직 정하지 않았습니다. 팀에서 라이선스를 정한 뒤 `LICENSE` 파일을 추가할 예정입니다.
