# 기여 안내

## 작업 순서

1. 할 일은 [Issues](../../issues)에 먼저 등록하고 담당자를 정합니다.
2. 각자 계정으로 브랜치를 만듭니다. 이름은 `기능/짧은-설명` 또는 `fix/짧은-설명` 형식을 씁니다.
3. 작업 후 Pull Request를 열고, 관련 Issue 번호를 본문에 적습니다(`Closes #3`).
4. 다른 팀원 한 명 이상이 리뷰한 뒤 `main`에 병합합니다.
5. GitHub Actions 테스트가 통과해야 병합합니다.

## 로컬에서 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_app.py test_polish.py test_evaluate.py
.\.venv\Scripts\python.exe evaluate.py
```

테스트는 API를 호출하지 않으므로 키가 필요 없습니다.

## 지켜야 할 것

- API 키, `.env`, `.streamlit/secrets.toml`은 절대 커밋하지 않습니다. (`.gitignore`에 포함)
- 학번·연락처 같은 개인정보가 들어간 문서(`*.hwpx` 등)는 올리지 않습니다.
- `--live` 평가 결과(`evaluation-results*.jsonl`)는 유료 호출 결과와 자료가 들어갈 수 있어 커밋하지 않습니다.
- AI가 만든 인용·수치는 원문과 대조하는 기존 검증(`validate_citation`)을 거치게 합니다.
