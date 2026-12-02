"""데모, 꼬리질문, 재답변 비교, 원본 보기와 기록 호환성 검사."""

import io
import json
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

import app
import test_app as helpers
from test_app import PRESENTATION, REFERENCE, FakeAPI, analysis_data, questions_data, feedback_data


def make_run():
    return {"id": "polish-test", "presentation": app.extract_document("p.pdf", PRESENTATION),
            "reference": app.extract_document("r.txt", REFERENCE), "rubric": app.DEFAULT_RUBRIC,
            "analysis": app.Analysis.model_validate(analysis_data()),
            "questions": app.Questions.model_validate(questions_data()), "followups": {},
            "history": {1: [{"answer": "100 samples", "feedback": app.Feedback.model_validate(feedback_data())}]}}


class ConversationTests(unittest.TestCase):
    def test_unchanged_answer_does_not_call_api_or_lose_comparison_retry(self):
        run = make_run()
        history = run["history"][1]
        history.append({"answer": "revised answer", "feedback": history[0]["feedback"],
                        "comparison_error": "temporary failure"})
        with patch.object(app.genai, "Client") as client:
            with self.assertRaisesRegex(app.AppError, "이미 평가한 답변"):
                app.submit_answer("test", run, run["questions"].questions[0], history, "  revised answer\n")
            client.assert_not_called()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[-1]["comparison_error"], "temporary failure")

    def test_internal_whitespace_change_is_not_silently_discarded(self):
        run, fake = make_run(), FakeAPI()
        with patch.object(app.genai, "Client", fake.factory):
            app.submit_answer("test", run, run["questions"].questions[0], run["history"][1], "100samples")
        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(run["history"][1][-1]["answer"], "100samples")

    def test_revision_payload_and_success(self):
        run, fake = make_run(), FakeAPI()
        history = run["history"][1]
        with patch.object(app.genai, "Client", fake.factory):
            app.submit_answer("test", run, run["questions"].questions[0], history, "100 samples selected randomly")
        self.assertEqual(len(fake.requests), 2)
        payload = json.loads(fake.requests[-1]["user"])
        self.assertEqual(payload["이전답변"], "100 samples")
        self.assertEqual(payload["이번답변"], history[-1]["answer"])
        self.assertTrue(payload["이전개선제안"])
        self.assertIn("comparison", history[-1])

    def test_comparison_failure_preserves_paid_feedback(self):
        run = make_run()
        with patch.object(app, "evaluate_answer", return_value=app.Feedback.model_validate(feedback_data())), \
             patch.object(app, "compare_answers", side_effect=app.AppError("temporary failure")):
            app.submit_answer("test", run, run["questions"].questions[0], run["history"][1], "new answer")
        self.assertEqual(len(run["history"][1]), 2)
        self.assertEqual(run["history"][1][-1]["answer"], "new answer")
        self.assertIn("comparison_error", run["history"][1][-1])

    def test_followup_chain_requires_answers_and_stops_at_two(self):
        run, fake = make_run(), FakeAPI()
        with patch.object(app.genai, "Client", fake.factory):
            with self.assertRaises(app.AppError):
                app.generate_followup("test", run, 2)
            first = app.generate_followup("test", run, 1)
            run["followups"][1] = [first]
            self.assertEqual(first["based_on_answer"], "100 samples")
            with self.assertRaises(app.AppError):
                app.generate_followup("test", run, 1)
            app.submit_answer("test", run, first["question"], first["history"], "random sample selection")
            second = app.generate_followup("test", run, 1)
            run["followups"][1].append(second)
            self.assertEqual(second["based_on_answer"], "random sample selection")
            with self.assertRaises(app.AppError):
                app.generate_followup("test", run, 1)
        self.assertEqual(len(fake.requests), 3)

    def test_followup_context_boundary_and_duplicate_rejection(self):
        run, fake = make_run(), FakeAPI()
        size = app.json_bytes(app.base_payload(run["presentation"], run["reference"], run["rubric"]))
        run["presentation"].segments[0] = app.Segment(1, run["presentation"].segments[0].text + "x" * (app.MAX_MATERIAL_BYTES - size))
        question = run["questions"].questions[0]
        question.intent += "x" * (app.MAX_QUESTION_BYTES - app.json_bytes(question.model_dump()))
        run["history"][1][0]["answer"] = "😀" * 5000
        with patch.object(app.genai, "Client", fake.factory):
            app.generate_followup("test", run, 1)
        self.assertLessEqual(len((fake.requests[0]["system"] + fake.requests[0]["user"]).encode()), app.MAX_REQUEST_BYTES)
        with patch.object(app, "call_ai", return_value=question), self.assertRaises(app.AppError):
            app.generate_followup("test", run, 1)

    def test_new_archive_preserves_followups_and_comparisons(self):
        run, fake = make_run(), FakeAPI()
        with patch.object(app.genai, "Client", fake.factory):
            app.submit_answer("test", run, run["questions"].questions[0], run["history"][1], "a revised answer")
            run["followups"][1] = [app.generate_followup("test", run, 1)]
        data = app.export_practice(run)
        restored = app.import_practice(data)
        self.assertEqual(restored["followups"], run["followups"])
        self.assertEqual(restored["history"], run["history"])
        report = app.practice_report(restored)
        self.assertIn("원질문 1의 꼬리질문 1", report)
        self.assertIn("이전 답변보다 보완된 점", report)
        self.assertEqual(report.count("AI 심사위원 — 연습 보고서"), 1)

    def test_legacy_v1_import_and_invalid_followup(self):
        run = make_run()
        old = json.loads(app.export_practice(run))
        old["version"] = 1
        old.pop("followups")
        old.pop("demo")
        for finding in old["analysis"]["findings"]:
            finding.pop("comparison_conditions")
            finding.pop("needed_evidence")
        restored = app.import_practice(json.dumps(old).encode())
        self.assertEqual(restored["followups"], {})
        bad = json.loads(app.export_practice(run))
        bad["history"]["1"][0]["comparison_error"] = "no prior answer"
        with self.assertRaises(app.AppError):
            app.import_practice(json.dumps(bad).encode())
        bad = json.loads(app.export_practice(run))
        bad["followups"] = {"1": [{"question": questions_data()["questions"][1], "based_on_answer": "nonexistent", "history": []}]}
        with self.assertRaises(app.AppError):
            app.import_practice(json.dumps(bad).encode())


class DemoAndScreenTests(unittest.TestCase):
    @staticmethod
    def switch_away_and_back(at, run_id):
        helpers.ScreenTests.click(at, "샘플 데모 열기")
        next(s for s in at.selectbox if s.label == "이번 접속의 연습 기록").select(run_id).run()
        helpers.ScreenTests.click(at, "선택한 연습 열기")

    def test_failed_submission_survives_switching_runs(self):
        with patch.object(app, "configured_api_key", return_value="test"), \
             patch.object(app, "evaluate_answer", side_effect=app.AppError("temporary failure")):
            at = AppTest.from_string("from app import main\nmain()")
            at.session_state["run"] = make_run()
            at.run()
            next(t for t in at.text_area if t.label == "질문 1에 대한 내 답변").set_value("unsent revision after failure")
            helpers.ScreenTests.click(at, "답변 피드백 받기")
            self.switch_away_and_back(at, "polish-test")
            self.assertEqual(next(t for t in at.text_area if t.label == "질문 1에 대한 내 답변").value,
                             "unsent revision after failure")
            self.assertEqual(len(at.session_state["run"]["history"][1]), 1)

    def test_root_and_followup_drafts_survive_switch_without_api(self):
        run = make_run()
        run["followups"][1] = [{"question": run["questions"].questions[1],
                                "based_on_answer": "100 samples", "history": []}]
        with patch.object(app, "configured_api_key", return_value=""), patch.object(app.genai, "Client") as client:
            at = AppTest.from_string("from app import main\nmain()")
            at.session_state["run"] = run
            at.run()
            for label, button_index, text in [("질문 1", 0, "draft root"), ("꼬리질문 1-1", 1, "draft followup")]:
                next(t for t in at.text_area if t.label == f"{label}에 대한 내 답변").set_value(text)
                helpers.ScreenTests.click(at, "초안 저장 (무료)", button_index)
            self.switch_away_and_back(at, "polish-test")
            self.assertEqual(next(t for t in at.text_area if t.label == "질문 1에 대한 내 답변").value, "draft root")
            self.assertEqual(next(t for t in at.text_area if t.label == "꼬리질문 1-1에 대한 내 답변").value, "draft followup")
            self.assertEqual(len(run["history"][1]), 1)
            self.assertEqual(run["followups"][1][0]["history"], [])
            restored = app.import_practice(app.export_practice(run))
            self.assertNotIn("drafts", restored)
            client.assert_not_called()

    def test_saved_empty_draft_does_not_restore_old_answer(self):
        with patch.object(app, "configured_api_key", return_value=""), patch.object(app.genai, "Client") as client:
            at = AppTest.from_string("from app import main\nmain()")
            at.session_state["run"] = make_run()
            at.run()
            next(t for t in at.text_area if t.label == "질문 1에 대한 내 답변").set_value("")
            helpers.ScreenTests.click(at, "초안 저장 (무료)")
            self.switch_away_and_back(at, "polish-test")
            self.assertEqual(next(t for t in at.text_area if t.label == "질문 1에 대한 내 답변").value, "")
            client.assert_not_called()

    def test_failed_comparison_retry_preserves_history_and_retry_button(self):
        run = make_run()
        history = run["history"][1]
        history.append({"answer": "second", "feedback": history[0]["feedback"], "comparison_error": "first failure"})
        with patch.object(app, "configured_api_key", return_value="test"), \
             patch.object(app, "compare_answers", side_effect=app.AppError("retry failure")) as compare, \
             patch.object(app, "evaluate_answer") as evaluate:
            at = AppTest.from_string("from app import main\nmain()")
            at.session_state["run"] = run
            at.run()
            helpers.ScreenTests.click(at, "답변 비교만 재시도")
            self.assertTrue(any("retry failure" in error.value for error in at.error))
            self.assertTrue(any(b.label == "답변 비교만 재시도" for b in at.button))
            self.assertEqual(len(history), 2)
            self.assertNotIn("comparison", history[1])
            self.assertEqual(history[1]["comparison_error"], "first failure")
            compare.assert_called_once()
            evaluate.assert_not_called()

    def test_old_failed_comparison_can_be_retried_without_regrading(self):
        run = make_run()
        history = run["history"][1]
        feedback = history[0]["feedback"]
        history.extend([{"answer": "second", "feedback": feedback, "comparison_error": "temporary failure"},
                        {"answer": "third", "feedback": feedback}])
        result = app.RevisionComparison(improved=["clearer"], unresolved=[], next_step="practice")
        with patch.object(app, "configured_api_key", return_value="test"), \
             patch.object(app, "compare_answers", return_value=result) as compare, \
             patch.object(app, "evaluate_answer") as evaluate:
            at = AppTest.from_string("from app import main\nmain()")
            at.session_state["run"] = run
            at.run()
            retries = [b for b in at.button if b.label == "답변 비교만 재시도"]
            self.assertEqual(len(retries), 1)
            helpers.ScreenTests.click(at, "답변 비교만 재시도")
            compare.assert_called_once_with(app.AIConfig("gemini", "test", app.MODEL), run["questions"].questions[0], history[0], history[1])
            evaluate.assert_not_called()
            self.assertNotIn("comparison_error", history[1])
            self.assertEqual(history[1]["comparison"], result)
            self.assertEqual(len(history), 3)

    def test_repeated_submit_preserves_feedback_without_api(self):
        with patch.object(app, "configured_api_key", return_value="test"), patch.object(app.genai, "Client") as client:
            at = AppTest.from_string("from app import main\nmain()")
            at.session_state["run"] = make_run()
            at.run()
            helpers.ScreenTests.click(at, "답변 피드백 받기")
            self.assertTrue(any("이미 평가한 답변" in error.value for error in at.error))
            self.assertEqual(len(at.session_state["run"]["history"][1]), 1)
            client.assert_not_called()

    def test_demo_and_page_render_without_api(self):
        with patch.object(app.genai, "Client") as client:
            run = app.make_demo_run()
            image = Image.open(io.BytesIO(app.render_pdf_page(run["raw_pdfs"]["presentation"], 2)))
            self.assertLessEqual(image.width, 901)
            self.assertLessEqual(image.height, 1201)
            self.assertGreater(image.width, 100)
            for function, args in [(app.generate_questions, ("", run)),
                                   (app.generate_followup, ("", run, 1)),
                                   (app.evaluate_answer, ("", run, run["questions"].questions[0], "answer"))]:
                with self.assertRaises(app.AppError):
                    function(*args)
            client.assert_not_called()
        with self.assertRaises(app.AppError):
            app.render_pdf_page(run["raw_pdfs"]["presentation"], 99)
        restored = app.import_practice(app.export_practice(run))
        self.assertTrue(restored["demo"])
        self.assertNotIn("raw_pdfs", restored)

    def test_demo_screen_disables_live_controls_and_renders_pages(self):
        with patch.object(app, "configured_api_key", return_value=""), patch.object(app.genai, "Client") as client:
            at = AppTest.from_string("from app import main\nmain()").run()
            helpers.ScreenTests.click(at, "샘플 데모 열기")
            self.assertTrue(at.session_state["run"]["demo"])
            self.assertTrue(all(b.disabled for b in at.button if b.label == "답변 피드백 받기" or "꼬리질문 생성" in b.label))
            next(c for c in at.checkbox if c.label == "원본 페이지도 보기").check().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["run"]["page_images"]), 2)
            client.assert_not_called()

    def test_followup_screen_roundtrip(self):
        fake = FakeAPI()
        with patch.object(app, "configured_api_key", return_value="test"), patch.object(app.genai, "Client", fake.factory):
            at = AppTest.from_string("from app import main\nmain()")
            at.session_state["run"] = make_run()
            at.run()
            helpers.ScreenTests.click(at, "질문 1 꼬리질문 생성 (1/2)")
            self.assertEqual(len(at.session_state["run"]["followups"][1]), 1)
            self.assertTrue(next(b for b in at.button if b.label == "질문 1 꼬리질문 생성 (2/2)").disabled)
            next(t for t in at.text_area if t.label == "꼬리질문 1-1에 대한 내 답변").set_value("random sample selection")
            helpers.ScreenTests.click(at, "답변 피드백 받기", 1)
            helpers.ScreenTests.click(at, "질문 1 꼬리질문 생성 (2/2)")
            self.assertEqual(len(at.session_state["run"]["followups"][1]), 2)
            self.assertFalse(any(b.label.startswith("질문 1 꼬리질문 생성") for b in at.button))
            self.assertEqual(len(fake.requests), 3)
            self.assertTrue(any("마지막 꼬리질문에 답변하면" in c.value for c in at.caption))
            self.assertTrue(any("기본 질문 1/3개 · 생성된 꼬리질문 1/2개" in c.value for c in at.caption))
            next(t for t in at.text_area if t.label == "꼬리질문 1-2에 대한 내 답변").set_value("additional validation")
            helpers.ScreenTests.click(at, "답변 피드백 받기", 2)
            self.assertTrue(any("꼬리질문 2개에 모두 답변했습니다" in c.value for c in at.caption))
            self.assertTrue(any("기본 질문 1/3개 · 생성된 꼬리질문 2/2개" in c.value for c in at.caption))


if __name__ == "__main__":
    unittest.main()
