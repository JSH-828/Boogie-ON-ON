"""평가 점수 계산 자체의 오류를 막는 테스트. 실제 API 호출 없음."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = evaluate.load_cases(Path(__file__).with_name("eval_cases.json"))
        self.case = next(c for c in self.dataset.cases if c.group == "numeric_mismatch")
        self.pres, self.ref = self.case.documents()

    def prediction(self):
        return app.Analysis(summary="테스트", limitations=[], findings=[app.Finding(
            category="수치 불일치", presentation=app.Citation(location=2, quote=self.case.presentation[1]),
            reference=app.Citation(location=1, quote=self.case.reference[0]),
            explanation="차이 있음", suggestion="수치 확인")])

    def test_corpus_has_30_cases_and_10_clean(self):
        self.assertEqual(len(self.dataset.cases), 30)
        self.assertEqual(sum(not c.expected for c in self.dataset.cases), 10)
        self.assertEqual(len({c.id for c in self.dataset.cases}), 30)

    def test_duplicate_findings_do_not_double_count(self):
        analysis = self.prediction()
        analysis.findings.append(analysis.findings[0])
        result = evaluate.match_findings(self.case, analysis)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))

    def test_missed_and_spurious_findings(self):
        analysis = self.prediction()
        analysis.findings[0].category = "논리적 빈틈"
        result = evaluate.match_findings(self.case, analysis)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_metrics_clean_cases_and_failures(self):
        clean = next(c for c in self.dataset.cases if not c.expected)
        with patch.object(app, "analyze_materials", return_value=self.prediction()):
            positive = evaluate.evaluate_case(self.case, "fake-key")
            false_alarm = evaluate.evaluate_case(clean, "fake-key")
        with patch.object(app, "analyze_materials", side_effect=app.AppError("test")):
            failure = evaluate.evaluate_case(clean, "fake-key")
        metrics = evaluate.summarize([positive, false_alarm, failure])
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["clean_case_false_positive_rate"], 1.0)
        self.assertEqual(metrics["failed_analyses"], 1)
        self.assertEqual(metrics["successful_analyses"], 2)
        self.assertIsNone(evaluate.summarize([])["recall"])

    def test_gold_labels_not_sent_to_analysis(self):
        with patch.object(app, "analyze_materials", return_value=self.prediction()) as analyze:
            evaluate.evaluate_case(self.case, "fake-key")
        analyze.assert_called_once_with("fake-key", self.pres, self.ref, app.DEFAULT_RUBRIC)

    def test_dry_run_never_calls_api(self):
        with patch.object(app, "analyze_materials") as analyze, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate.main([]), 0)
            self.assertEqual(evaluate.main(["--limit", "0"]), 1)
        analyze.assert_not_called()

    def test_live_needs_key_and_never_overwrites_results(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}), patch.object(app, "analyze_materials") as analyze, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate.main(["--live"]), 1)
            analyze.assert_not_called()
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "existing.jsonl"
            target.write_text("keep this", encoding="utf-8")
            with patch.dict("os.environ", {"GEMINI_API_KEY": "fake-key", "GOOGLE_API_KEY": ""}), patch.object(app, "analyze_materials") as analyze, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(["--live", "--output", str(target)]), 1)
                analyze.assert_not_called()
            self.assertEqual(target.read_text(encoding="utf-8"), "keep this")

    def test_live_pipeline_records_results_without_key(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "result.jsonl"
            with patch.dict("os.environ", {"GEMINI_API_KEY": "fake-secret-key", "GOOGLE_API_KEY": ""}), \
                 patch.object(app, "analyze_materials", return_value=app.Analysis(summary="test", findings=[], limitations=[])), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(["--live", "--limit", "2", "--output", str(target)]), 0)
            text = target.read_text(encoding="utf-8")
            records = [json.loads(line) for line in text.splitlines()]
            self.assertEqual([r["kind"] for r in records], ["metadata", "case", "case", "summary"])
            self.assertEqual(records[-1]["clean_case_false_positive_rate"], 0.0)
            self.assertIsNone(records[-1]["recall"])
            self.assertNotIn("fake-secret-key", text)

    def test_live_uses_selected_provider_key_and_records_no_secret(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "claude.jsonl"
            with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "ant-secret", "AI_PROVIDER": ""}), \
                 patch.object(app, "analyze_materials", return_value=app.Analysis(summary="t", findings=[], limitations=[])) as analyze, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(["--live", "--limit", "1", "--provider", "anthropic", "--output", str(target)]), 0)
            config = analyze.call_args.args[0]
            self.assertEqual((config.provider, config.model, config.api_key), ("anthropic", "claude-opus-5-5", "ant-secret"))
            text = target.read_text(encoding="utf-8")
            self.assertNotIn("ant-secret", text)
            self.assertEqual(json.loads(text.splitlines()[0])["provider"], "anthropic")
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}), patch.object(app, "analyze_materials") as analyze, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate.main(["--live", "--provider", "openai"]), 1)
        analyze.assert_not_called()

    def test_question_failure_preserves_analysis_metrics(self):
        with patch.object(app, "analyze_materials", return_value=self.prediction()), \
             patch.object(app, "generate_questions", side_effect=app.AppError("test")):
            record = evaluate.evaluate_case(self.case, "fake-key", questions=True)
        metrics = evaluate.summarize([record])
        self.assertEqual(metrics["successful_analyses"], 1)
        self.assertEqual(metrics["failed_question_generations"], 1)
        self.assertEqual(metrics["tp"], 1)

    def human_record(self):
        with patch.object(app, "analyze_materials", return_value=self.prediction()):
            record = evaluate.evaluate_case(self.case, "fake")
        record["human_case_reviewed"] = True
        row = record["matching"]["human_review"][0]
        row.update(human_is_valid=True, human_expected_index=0)
        return record

    def test_human_verdict_overrides_automatic_match(self):
        record = self.human_record()
        self.assertEqual(record["matching"]["tp"], 1)
        record["matching"]["human_review"][0].update(human_is_valid=False, human_expected_index=None)
        manual = evaluate.summarize_human([record])
        self.assertEqual((manual["tp"], manual["fp"], manual["fn"]), (0, 1, 1))
        self.assertEqual(manual["reviewed_cases"], 1)
        record["human_case_reviewed"] = False
        pending = evaluate.summarize_human([record])
        self.assertIsNone(pending["precision"])
        self.assertEqual(pending["unreviewed_successful_cases"], 1)

    def test_human_review_requires_complete_valid_annotations(self):
        record = self.human_record()
        record["matching"]["human_review"][0]["human_is_valid"] = None
        with self.assertRaises(ValueError):
            evaluate.summarize_human([record])
        record = self.human_record()
        record["matching"]["human_review"][0]["human_expected_index"] = True
        with self.assertRaises(ValueError):
            evaluate.summarize_human([record])
        record = self.human_record()
        record["matching"]["human_review"].append(record["matching"]["human_review"][0])
        with self.assertRaises(ValueError):
            evaluate.summarize_human([record])

    def test_human_question_average_uses_complete_rows(self):
        record = self.human_record()
        record["questions"] = [{}, {}, {}]
        record["question_human_review"] = [
            {"question_number": 1, "relevance_1_to_5": 5, "depth_1_to_5": 4, "answerability_1_to_5": 3},
            {"question_number": 2, "relevance_1_to_5": 1, "depth_1_to_5": None, "answerability_1_to_5": 5},
            {"question_number": 3, "relevance_1_to_5": None, "depth_1_to_5": None, "answerability_1_to_5": None},
        ]
        metrics = evaluate.summarize_human([record])
        self.assertEqual(metrics["reviewed_questions"], 1)
        self.assertEqual(metrics["incomplete_questions"], 2)
        self.assertEqual(metrics["question_means"]["relevance_1_to_5"], 5)
        record["question_human_review"][0]["depth_1_to_5"] = 6
        with self.assertRaises(ValueError):
            evaluate.summarize_human([record])

    def test_baseline_uses_same_schema_and_no_gold_labels(self):
        with patch.object(app, "call_ai", return_value=self.prediction()) as call:
            result = evaluate.evaluate_case(self.case, "fake", method="baseline")
        self.assertEqual(result["method"], "baseline")
        key, prompt, payload, schema = call.call_args.args
        self.assertEqual(prompt, evaluate.BASELINE_ANALYSIS_PROMPT)
        self.assertEqual(schema, app.Analysis)
        self.assertEqual(payload, app.base_payload(self.pres, self.ref, app.DEFAULT_RUBRIC))

    def test_compare_cli_groups_two_methods(self):
        analysis = app.Analysis(summary="test", findings=[], limitations=[])
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "comparison.jsonl"
            with patch.dict("os.environ", {"GEMINI_API_KEY": "fake", "GOOGLE_API_KEY": ""}), \
                 patch.object(app, "analyze_materials", return_value=analysis), \
                 patch.object(app, "call_ai", return_value=analysis), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(["--live", "--limit", "1", "--compare", "--output", str(target)]), 0)
            rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["method"] for r in rows if r["kind"] == "case"], ["structured", "baseline"])
            self.assertEqual(set(rows[-1]["by_method"]), {"structured", "baseline"})

    def test_human_cli_no_api_and_duplicate_protection(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "reviewed.jsonl"
            record = self.human_record()
            line = json.dumps(record, ensure_ascii=False) + "\n"
            target.write_text(line, encoding="utf-8")
            output = io.StringIO()
            with patch.object(app, "call_ai") as api, contextlib.redirect_stdout(output):
                self.assertEqual(evaluate.main(["--human-review", str(target)]), 0)
                api.assert_not_called()
            self.assertEqual(json.loads(output.getvalue())["structured"]["tp"], 1)
            target.write_text(line + line, encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate.review_results(target)


if __name__ == "__main__":
    unittest.main()
