"""AI 품질 평가 도구. 기본 실행은 데이터 검사만 하며 API를 호출하지 않는다.

python evaluate.py
python evaluate.py --live --limit 3 --questions --output evaluation-results.jsonl
python evaluate.py --live --limit 3 --model gemini-3.6-flash --thinking medium
python evaluate.py --live --limit 3 --provider openai --model gpt-5.5
python evaluate.py --live --limit 3 --provider anthropic

--live는 실제 API 호출이다(유료 또는 무료 한도 차감). 키는 제공자별 환경변수
(GEMINI_API_KEY/GOOGLE_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, AI_COMPATIBLE_API_KEY)에서 읽는다.
모델 기본값은 앱과 같은 제공자별 기본 모델이다.
합성 자료의 자동 매칭 지표는 실제 서비스 품질의 확정 수치가 아니다.
출력의 예상 정답/AI 지적을 사람이 재검토하고 질문 평가란을 채워야 한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError

import app


# 동일한 모델/자료/출력 스키마/인용 후처리를 유지하고 작업 지시문만 단순화한다.
# 자유형 채팅 서비스 전체와의 비교가 아닌 프롬프트 구성의 통제 비교이다.
BASELINE_ANALYSIS_PROMPT = "발표자료와 참고자료를 검토하여 잘못된 수치, 근거가 부족한 주장, 논리적 문제를 찾아 설명하고 수정 방향을 제시해 주세요. 문제는 최대 10개이며 정확한 인용 위치를 포함해 주세요."
BASELINE_QUESTIONS_PROMPT = "주어진 발표자료와 심사기준에 따라 예상 질문을 정확히 3개 만들어 주세요. 각 질문의 의도와 정확한 발표자료 인용을 포함해 주세요."


class ExpectedFinding(app.OutputModel):
    category: Literal["수치 불일치", "출처 확인 필요", "논리적 빈틈"]
    location: int = Field(ge=1)
    anchor: str = Field(min_length=1)


class EvaluationCase(app.OutputModel):
    id: str = Field(min_length=1)
    group: str
    presentation: list[str] = Field(min_length=1)
    reference: list[str] = Field(min_length=1)
    expected: list[ExpectedFinding]

    def documents(self) -> tuple[app.Document, app.Document]:
        # 이 세트는 추출 이후 AI 로직을 평가한다. 페이지 인덱스는 유지하지만
        # PDF 파서/OCR/표 읽기 품질까지 검증한 것으로 주장하지 않는다.
        return (
            app.Document(f"{self.id}-발표", "페이지", [app.Segment(i, text) for i, text in enumerate(self.presentation, 1)], []),
            app.Document(f"{self.id}-참고", "페이지", [app.Segment(i, text) for i, text in enumerate(self.reference, 1)], []),
        )


class EvaluationSet(app.OutputModel):
    version: Literal[1]
    description: str
    cases: list[EvaluationCase] = Field(min_length=1)


def load_cases(path: Path) -> EvaluationSet:
    dataset = EvaluationSet.model_validate_json(path.read_bytes())
    ids = [case.id for case in dataset.cases]
    if len(ids) != len(set(ids)):
        raise ValueError("중복된 평가 ID가 있습니다.")
    for case in dataset.cases:
        presentation, reference = case.documents()
        app.validate_materials(presentation, reference, app.DEFAULT_RUBRIC)
        for expected in case.expected:
            app.validate_citation(app.Citation(location=expected.location, quote=expected.anchor), presentation)
    return dataset


def match_findings(case: EvaluationCase, analysis: app.Analysis) -> dict:
    """정답과 예측을 1:1로 매칭한다. 중복 지적은 추가 TP로 계산하지 않는다.

    유형·발표 위치가 같고 인용에 정답 anchor가 포함되어야 후보 일치이다.
    의미가 맞아도 짧게 인용하면 FN이 될 수 있고, 인용이 맞아도 설명이
    틀리면 실제로는 TP가 아닐 수 있다. 반드시 사람의 최종 판정을 병행한다.
    """
    matched = set()
    decisions = []
    for index, finding in enumerate(analysis.findings):
        expected_index = next((i for i, expected in enumerate(case.expected)
                               if i not in matched and expected.category == finding.category
                               and expected.location == finding.presentation.location
                               and app.normalize(expected.anchor) in app.normalize(finding.presentation.quote)), None)
        if expected_index is not None:
            matched.add(expected_index)
        decisions.append({"finding_index": index, "candidate_expected_index": expected_index,
                          "human_is_valid": None, "human_expected_index": None, "review_note": ""})
    return {"tp": len(matched), "fp": len(analysis.findings) - len(matched),
            "fn": len(case.expected) - len(matched), "human_review": decisions}


def summarize(records: list[dict]) -> dict:
    success = [r for r in records if r["status"] == "ok"]
    tp = sum(r["matching"]["tp"] for r in success)
    fp = sum(r["matching"]["fp"] for r in success)
    fn = sum(r["matching"]["fn"] for r in success)
    clean = [r for r in success if not r["expected"]]
    flagged_clean = sum(bool(r["analysis"]["findings"]) for r in clean)
    return {
        "metric_type": "automatic_candidate_matching_requires_human_review",
        "attempted": len(records), "successful_analyses": len(success),
        "failed_analyses": len(records) - len(success),
        "failed_question_generations": sum(bool(r.get("question_error")) for r in success),
        "partial_analyses": sum(any(s.startswith("[부분 결과]") for s in r["analysis"]["limitations"]) for r in success),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "clean_cases": len(clean), "flagged_clean_cases": flagged_clean,
        "clean_case_false_positive_rate": flagged_clean / len(clean) if clean else None,
        "note": "호출 실패 사례는 탐지 지표 분모에서 제외하고 실패 건수로 별도 보고합니다. 부분 결과의 제외 항목은 정답을 찾지 못하면 FN입니다. null은 계산 불가이며 0점이나 완벽함을 뜻하지 않습니다.",
    }


def evaluate_case(case: EvaluationCase, key: str | app.AIConfig, *, questions: bool = False, method: str = "structured") -> dict:
    if method not in {"structured", "baseline"}:
        raise ValueError("지원하지 않는 평가 방식입니다.")
    presentation, reference = case.documents()
    result = {"kind": "case", "case_id": case.id, "group": case.group, "method": method,
              "human_case_reviewed": False,
              "expected": [e.model_dump() for e in case.expected]}
    try:
        # 정답(expected)은 이 호출에 전달하지 않는다.
        if method == "structured":
            analysis = app.analyze_materials(key, presentation, reference, app.DEFAULT_RUBRIC)
        else:
            raw = app.call_ai(key, BASELINE_ANALYSIS_PROMPT,
                              app.base_payload(presentation, reference, app.DEFAULT_RUBRIC), app.Analysis)
            analysis = app.recover_analysis(raw, presentation, reference)
    except app.AppError as error:
        return {**result, "status": "error", "error": str(error)}
    result.update(status="ok", analysis=analysis.model_dump(), matching=match_findings(case, analysis))
    if questions:
        run = {"presentation": presentation, "reference": reference, "rubric": app.DEFAULT_RUBRIC, "analysis": analysis}
        try:
            if method == "structured":
                generated = app.generate_questions(key, run)
            else:
                generated = app.call_ai(key, BASELINE_QUESTIONS_PROMPT,
                                        app.base_payload(presentation, reference, app.DEFAULT_RUBRIC), app.Questions)
                app.validate_questions(generated, presentation)
            result["questions"] = generated.model_dump()["questions"]
            result["question_human_review"] = [
                {"question_number": n, "relevance_1_to_5": None, "depth_1_to_5": None,
                 "answerability_1_to_5": None, "note": ""} for n in range(1, 4)]
        except app.AppError as error:
            result["question_error"] = str(error)
    return result


def summarize_human(records: list[dict]) -> dict:
    """완료 표시한 사람 판정을 별도로 집계한다. 자동 판정을 대체값으로 쓰지 않는다."""
    reviewed = []
    question_scores = {name: [] for name in ["relevance_1_to_5", "depth_1_to_5", "answerability_1_to_5"]}
    incomplete_questions = 0
    for record in records:
        if record["status"] != "ok" or record.get("human_case_reviewed") is not True:
            continue
        rows = record["matching"]["human_review"]
        count = len(record["analysis"]["findings"])
        if len(rows) != count or any(type(row.get("finding_index")) is not int for row in rows) or {row["finding_index"] for row in rows} != set(range(count)):
            raise ValueError(f"{record['case_id']}: 모든 지적의 사람 판정을 한 번씩 입력해 주세요.")
        matched = set()
        for row in rows:
            valid, target = row.get("human_is_valid"), row.get("human_expected_index")
            if type(valid) is not bool:
                raise ValueError(f"{record['case_id']}: human_is_valid를 true/false로 입력해 주세요.")
            if valid:
                if type(target) is not int or not 0 <= target < len(record["expected"]):
                    raise ValueError(f"{record['case_id']}: 유효한 지적에 대응하는 정답 번호가 필요합니다. 정답 목록 밖의 오류라면 평가 정답을 먼저 보완해 주세요.")
                matched.add(target)
            elif target is not None:
                raise ValueError(f"{record['case_id']}: 잘못된 지적의 정답 번호는 null이어야 합니다.")
        item = deepcopy(record)
        item["matching"] = {"tp": len(matched), "fp": count - len(matched), "fn": len(record["expected"]) - len(matched)}
        reviewed.append(item)
        ratings = record.get("question_human_review", [])
        if not ratings:
            incomplete_questions += len(record.get("questions", []))
        numbers = [r.get("question_number") for r in ratings]
        if ratings and (any(type(n) is not int for n in numbers) or sorted(numbers) != list(range(1, len(record.get("questions", [])) + 1))):
            raise ValueError(f"{record['case_id']}: 질문별 평가 번호가 잘못되었습니다.")
        for rating in ratings:
            values = [rating.get(name) for name in question_scores]
            if any(v is not None and (type(v) is not int or not 1 <= v <= 5) for v in values):
                raise ValueError(f"{record['case_id']}: 질문 평점은 1~5 정수 또는 null이어야 합니다.")
            if any(v is None for v in values):
                incomplete_questions += 1
            else:
                for name in question_scores:
                    question_scores[name].append(rating[name])
    summary = summarize(reviewed)
    summary.update(metric_type="human_adjudicated", total_cases=len(records), reviewed_cases=len(reviewed),
                   unreviewed_successful_cases=sum(r["status"] == "ok" for r in records) - len(reviewed),
                   total_failed_analyses=sum(r["status"] != "ok" for r in records),
                   question_means={name: sum(values) / len(values) if values else None for name, values in question_scores.items()},
                   reviewed_questions=len(question_scores["relevance_1_to_5"]), incomplete_questions=incomplete_questions,
                   note="탐지 지표는 human_case_reviewed=true인 완료 사례만 대상으로 합니다. 미평가·실패 사례는 별도 표시합니다. 질문 평균은 세 점수를 모두 입력한 질문만 사용합니다.")
    return summary


def review_results(path: Path) -> dict:
    if path.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("평가 결과는 50MB 이하로 나누어 주세요.")
    records, seen = [], set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("JSONL의 각 줄은 객체여야 합니다.")
        if row.get("kind") != "case":
            continue
        method = row.get("method", "structured")
        if method not in {"structured", "baseline"} or not isinstance(row.get("case_id"), str) or row.get("status") not in {"ok", "error"}:
            raise ValueError("평가 방식, 사례 ID 또는 상태가 잘못되었습니다.")
        identity = (method, row["case_id"])
        if identity in seen:
            raise ValueError("같은 사례와 평가 방식의 중복 결과가 있습니다.")
        seen.add(identity)
        if row["status"] == "ok":
            app.Analysis.model_validate(row["analysis"])
            for expected in row["expected"]:
                ExpectedFinding.model_validate(expected)
        records.append({**row, "method": method})
    if not records:
        raise ValueError("사례 결과가 없는 파일입니다.")
    return {method: summarize_human([r for r in records if r["method"] == method]) for method in sorted({r["method"] for r in records})}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("eval_cases.json"))
    parser.add_argument("--live", action="store_true", help="실제 유료 API 호출")
    parser.add_argument("--questions", action="store_true", help="사례당 예상 질문 생성 1회 추가")
    parser.add_argument("--limit", type=int, help="실행할 사례 수 (기본: 전체)")
    parser.add_argument("--output", type=Path, default=Path("evaluation-results.jsonl"))
    parser.add_argument("--method", choices=["structured", "baseline"], default="structured")
    parser.add_argument("--compare", action="store_true", help="두 프롬프트 방식을 같은 사례에서 비교 (호출 수 2배)")
    parser.add_argument("--provider", choices=list(app.PROVIDERS), default=app.DEFAULT_PROVIDER,
                        help="AI 제공자 (기본: %(default)s)")
    parser.add_argument("--model", help="모델 ID (기본: 제공자별 기본 모델)")
    parser.add_argument("--base-url", default=os.getenv("AI_COMPATIBLE_BASE_URL", ""),
                        help="--provider compatible일 때 API 주소")
    parser.add_argument("--thinking", choices=sorted(app.THINKING_LEVELS), default=app.THINKING_LEVEL,
                        help="Gemini 3 계열 사고 수준 (기본: %(default)s)")
    parser.add_argument("--human-review", type=Path, help="사람 판정을 입력한 JSONL을 집계 (API 호출 없음)")
    args = parser.parse_args(argv)
    args.model = (args.model or app.default_model(args.provider)).strip()
    if args.human_review:
        try:
            print(json.dumps(review_results(args.human_review), ensure_ascii=False, indent=2))
            return 0
        except (OSError, ValueError, KeyError, TypeError, ValidationError) as error:
            print(f"사람 평가 결과 오류: {error}")
            return 1
    try:
        dataset = load_cases(args.cases)
        if args.limit is not None and not 1 <= args.limit <= len(dataset.cases):
            raise ValueError(f"--limit은 1~{len(dataset.cases)} 범위여야 합니다.")
    except (OSError, ValueError, ValidationError, app.AppError) as error:
        print(f"평가 데이터 오류: {error}")
        return 1
    cases = dataset.cases[:args.limit]
    methods = ["structured", "baseline"] if args.compare else [args.method]
    print(json.dumps({"dataset": dataset.description, "selected_cases": len(cases),
                      "groups": dict(Counter(c.group for c in cases)),
                      "clean_cases": sum(not c.expected for c in cases),
                      "mode": "live" if args.live else "data_check_only", "methods": methods, "provider": args.provider, "model": args.model,
                      "planned_calls_without_retries": len(cases) * len(methods) * (2 if args.questions else 1)}, ensure_ascii=False, indent=2))
    if not args.live:
        print("데이터 검사 완료. API는 호출하지 않았습니다. 실측에는 --live가 필요합니다.")
        return 0
    info = app.PROVIDERS[args.provider]
    secret = next((os.getenv(name, "").strip() for name in info["key_envs"] if os.getenv(name, "").strip()), "")
    if not secret:
        print(f"{info['key_envs'][0]} 환경변수를 설정해 주세요. API는 호출하지 않았습니다.")
        return 1
    if not args.model:
        print("--model에 모델 ID를 지정해 주세요. API는 호출하지 않았습니다.")
        return 1
    key = app.AIConfig(args.provider, secret, args.model, args.base_url.strip())
    try:
        app.check_config(key)
    except app.AppError as error:
        print(f"{error} API는 호출하지 않았습니다.")
        return 1
    app.THINKING_LEVEL = args.thinking
    try:
        # 결제되는 작업을 시작하기 전에 출력 경로를 확보한다. 기존 결과는
        # 덮어쓰지 않는다. 각 사례를 즉시 flush하여 중단돼도 앞선 결과를 보존한다.
        output = args.output.open("x", encoding="utf-8")
    except OSError:
        print("결과 파일을 만들 수 없습니다. 기존 파일과 다른 경로를 지정해 주세요.")
        return 1
    records = []
    with output:
        metadata = {"kind": "metadata", "timestamp": datetime.now(timezone.utc).isoformat(),
                    "provider": key.provider, "model": key.model,
                    "thinking_level": app.THINKING_LEVEL if key.provider == "gemini" and key.model.startswith("gemini-3") else None,
                    "dataset_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
                    "methods": methods,
                    "prompt_sha256": hashlib.sha256((app.BASE_PROMPT + app.ANALYSIS_PROMPT + app.QUESTIONS_PROMPT + BASELINE_ANALYSIS_PROMPT + BASELINE_QUESTIONS_PROMPT).encode()).hexdigest()}
        output.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        output.flush()
        for case in cases:
            for method in methods:
                record = evaluate_case(case, key, questions=args.questions, method=method)
                records.append(record)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                print(f"{len(records)}/{len(cases) * len(methods)} {case.id} ({method}): {record['status']}")
        metrics = summarize(records)
        metrics["by_method"] = {method: summarize([r for r in records if r["method"] == method]) for method in methods}
        output.write(json.dumps({"kind": "summary", **metrics}, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 1 if metrics["failed_analyses"] or metrics["failed_question_generations"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
