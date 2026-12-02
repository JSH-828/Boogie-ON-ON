"""실제 API 과금 없이 실행: python -m unittest -v test_app.py

실제 PDF 파서, google-genai SDK의 HTTP 요청·구조화 출력 처리, Streamlit 화면 흐름을
검증한다. AI의 질문 품질/탐지 정확도는 별도의 실제 자료 평가가 필요하다.
"""

import io
import json
import unittest
from unittest.mock import patch

import httpx  # google-genai·openai SDK의 HTTP 클라이언트
import httpx2  # anthropic SDK 2.x의 HTTP 클라이언트
from streamlit.testing.v1 import AppTest

import app


def make_pdf(page_texts):
    """추가 PDF 생성 라이브러리 없이 작은 ASCII PDF fixture를 만든다."""
    kids = " ".join(f"{4 + i * 2} 0 R" for i in range(len(page_texts)))
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{kids}] /Count {len(page_texts)} >>".encode(),
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(page_texts):
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + i * 2} 0 R >>".encode())
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode()
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    data = b"%PDF-1.4\n"
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:])
    data += f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return data


class Upload(io.BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name


PRESENTATION = make_pdf(["Accuracy is 90%.", "", "Test on 100 samples."])
REFERENCE = b"Study\n\nAccuracy is 80%.\nTest on 100 samples."


def analysis_data():
    return {"summary": "수치 비교 확인 필요", "findings": [{
        "category": "수치 불일치",
        "presentation": {"location": 1, "quote": "Accuracy is 90%."},
        "reference": {"location": 3, "quote": "Accuracy is 80%."},
        "explanation": "정확도에 10%p 차이가 있습니다.", "suggestion": "측정 조건을 확인하세요.",
    }], "limitations": ["발표 2페이지는 텍스트가 없습니다."]}


def questions_data():
    return {"questions": [{"question": text, "criterion": "근거 및 수치의 신뢰성 (30점)",
        "intent": "검증 방법 확인", "presentation": {"location": 3, "quote": "Test on 100 samples."}}
        for text in ["표본을 어떻게 선정했나요?", "대조군은 무엇인가요?", "어떤 실패 조건이 있나요?"]]}


def feedback_data():
    return {"directness": 4, "evidence_quality": 3, "logic": 4,
        "assessment": "표본 선정 근거를 보강하세요.", "strengths": ["질문에 직접 답했습니다."],
        "improvements": ["선정 기준을 밝히세요."], "improved_answer": "100개 표본을 사용했습니다. [추가 검증 필요]",
        "evidence": [{"source": "발표자료", "citation": {"location": 3, "quote": "Test on 100 samples."}}]}


def body_for(prompt, count):
    """시스템 지시문으로 어떤 기능의 요청인지 판단해 알맞은 모의 응답을 만든다."""
    if app.ANALYSIS_PROMPT in prompt:
        return analysis_data()
    if app.QUESTIONS_PROMPT in prompt:
        return questions_data()
    if app.REVISION_PROMPT in prompt:
        return {"improved": ["표본 선정 설명을 보완했습니다."], "unresolved": ["선정 근거는 추가 확인이 필요합니다."], "next_step": "근거를 첨부하세요."}
    if app.FOLLOWUP_PROMPT in prompt:
        return {**questions_data()["questions"][0], "question": f"선정 기준의 근거를 설명해 주세요. (후속 {count})"}
    if app.VISUAL_PROMPT in prompt:
        return {"pages": [{"location": 1, "kind": "그래프·차트", "content": "막대 그래프: Accuracy 80%"}]}
    return feedback_data()


class FakeAPI:
    """네트워크만 대체하며 google-genai SDK의 실제 요청 생성/응답 파싱 코드를 실행한다.

    requests에는 비교하기 쉽도록 model/system/user/generation_config로 정리한 요청을 남긴다.
    """
    def __init__(self, status=200, refusal=False, finish_reason="STOP", error_status=None, error_message="fake error"):
        self.status, self.refusal, self.finish_reason = status, refusal, finish_reason
        self.error_status, self.error_message = error_status, error_message
        self.requests = []
        self.real_client = app.genai.Client

    def handler(self, request):
        data = json.loads(request.content)
        self.requests.append({
            "model": request.url.path.rsplit("/", 1)[-1].split(":")[0],
            "api_key": request.headers.get("x-goog-api-key"),
            "system": data["systemInstruction"]["parts"][0]["text"],
            "user": data["contents"][0]["parts"][0]["text"],
            "generation_config": data["generationConfig"],
        })
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"code": self.status, "message": self.error_message,
                                                               "status": self.error_status or "TEST_ERROR"}})
        if self.refusal:
            # 입력이 안전 정책으로 차단되면 후보 없이 promptFeedback만 온다.
            return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
        body = body_for(self.requests[-1]["system"], len(self.requests))
        return httpx.Response(200, json={"candidates": [{"index": 0, "finishReason": self.finish_reason,
            "content": {"role": "model", "parts": [{"text": json.dumps(body, ensure_ascii=False)}]}}],
            "modelVersion": app.MODEL})

    def factory(self, **kwargs):
        options = kwargs["http_options"]
        options.retry_options = None  # 테스트에서는 재시도 대기 없이 바로 오류를 확인한다.
        options.httpx_client = httpx.Client(transport=httpx.MockTransport(self.handler))
        return self.real_client(**kwargs)


class DocumentTests(unittest.TestCase):
    def test_pdf_blank_page_does_not_shift_locations(self):
        document = app.extract_document("slides.pdf", PRESENTATION, presentation=True)
        self.assertEqual([s.location for s in document.segments], [1, 2, 3])
        self.assertEqual(document.segments[2].text, "Test on 100 samples.")
        self.assertEqual(len(document.warnings), 1)

    def test_txt_preserves_lines_and_encodings(self):
        for encoding in ["utf-8-sig", "utf-16", "cp949"]:
            with self.subTest(encoding=encoding):
                document = app.extract_document("참고.txt", "제목\n\n정확도 80%".encode(encoding))
                self.assertEqual(document.unit, "줄")
                self.assertEqual(document.segments[1].location, 3)
                self.assertEqual(document.segments[1].text, "정확도 80%")

    def test_invalid_uploads(self):
        for name, data in [("a.pdf", b""), ("a.pdf", b"not pdf"), ("a.pdf", b"%PDF-broken"),
                           ("a.pdf", make_pdf([""])), ("a.txt", b"\x00binary"),
                           ("a.txt", b" \n"), ("a.exe", b"text")]:
            with self.subTest(name=name, size=len(data)), self.assertRaises(app.AppError):
                app.extract_document(name, data)

    def test_limits(self):
        with patch.object(app, "MAX_FILE_BYTES", 10), self.assertRaises(app.AppError):
            app.extract_document("a.txt", b"a" * 11)
        with patch.object(app, "MAX_PAGES", 2), self.assertRaises(app.AppError):
            app.extract_document("a.pdf", PRESENTATION)
        with self.assertRaises(app.AppError):
            app.encode_payload({"text": "가" * app.MAX_REQUEST_BYTES}, "prompt")

    def test_fabricated_citations_and_missing_numeric_source(self):
        pres = app.extract_document("p.pdf", PRESENTATION)
        ref = app.extract_document("r.txt", REFERENCE)
        app.validate_citation(app.Citation(location=1, quote="Accuracy is\n90%."), pres)
        for location, quote in [(99, "Accuracy"), (2, "Accuracy"), (1, "Accuracy is 99%."), (1, " ")]:
            with self.subTest(location=location, quote=quote), self.assertRaises(app.AppError):
                app.validate_citation(app.Citation(location=location, quote=quote), pres)
        result = app.Analysis.model_validate(analysis_data())
        result.findings[0].reference = None
        with self.assertRaises(app.AppError):
            app.validate_analysis(result, pres, ref)

    def test_exactly_three_different_questions(self):
        pres = app.extract_document("p.pdf", PRESENTATION)
        result = app.Questions.model_validate(questions_data())
        app.validate_questions(result, pres)
        result.questions.pop()
        with self.assertRaises(app.AppError):
            app.validate_questions(result, pres)
        result.questions.append(result.questions[0])
        with self.assertRaises(app.AppError):
            app.validate_questions(result, pres)


class APITests(unittest.TestCase):
    def setUp(self):
        self.pres = app.extract_document("p.pdf", PRESENTATION)
        self.ref = app.extract_document("r.txt", REFERENCE)

    def test_all_three_features_with_real_sdk(self):
        fake = FakeAPI()
        with patch.object(app.genai, "Client", fake.factory):
            analysis = app.analyze_materials("test-key", self.pres, self.ref, app.DEFAULT_RUBRIC)
            run = {"presentation": self.pres, "reference": self.ref, "rubric": app.DEFAULT_RUBRIC, "analysis": analysis}
            questions = app.generate_questions("test-key", run)
            feedback = app.evaluate_answer("test-key", run, questions.questions[0], "100 samples")
        self.assertEqual(len(fake.requests), 3)
        self.assertEqual(feedback.directness, 4)
        for request in fake.requests:
            self.assertEqual(request["model"], app.MODEL)
            self.assertEqual(request["api_key"], "test-key")
            self.assertEqual(request["generation_config"]["responseMimeType"], "application/json")
            self.assertIn("responseJsonSchema", request["generation_config"])
            # 사용자 자료는 시스템 지시가 아니라 사용자 콘텐츠로만 전달된다.
            self.assertNotIn("100 samples", request["system"])
        self.assertIn("100 samples", fake.requests[-1]["user"])

    def test_api_failures_are_readable(self):
        for status in [400, 401, 403, 404, 429, 500, 503]:
            fake = FakeAPI(status=status)
            with self.subTest(status=status), patch.object(app.genai, "Client", fake.factory), self.assertRaises(app.AppError):
                app.analyze_materials("test-key", self.pres, self.ref, "rubric")

    def test_refusal_and_truncation(self):
        for fake in [FakeAPI(refusal=True), FakeAPI(finish_reason="MAX_TOKENS"), FakeAPI(finish_reason="SAFETY"),
                     FakeAPI(finish_reason="OTHER")]:
            with patch.object(app.genai, "Client", fake.factory), self.assertRaises(app.AppError):
                app.analyze_materials("test-key", self.pres, self.ref, "rubric")

    def test_missing_key_and_empty_answer_do_not_call_api(self):
        with patch.object(app.genai, "Client") as client:
            with self.assertRaises(app.AppError):
                app.analyze_materials("", self.pres, self.ref, "rubric")
            with self.assertRaises(app.AppError):
                app.evaluate_answer("test-key", {}, app.Questions.model_validate(questions_data()).questions[0], " ")
            client.assert_not_called()


class GeminiConfigTests(unittest.TestCase):
    def setUp(self):
        self.pres = app.extract_document("p.pdf", PRESENTATION)
        self.ref = app.extract_document("r.txt", REFERENCE)

    def test_specific_error_messages(self):
        cases = [(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.", "API 키가 유효하지"),
                 (404, "NOT_FOUND", "models/x is not found", app.MODEL),
                 (429, "RESOURCE_EXHAUSTED", "quota", "한도"),
                 (503, "UNAVAILABLE", "overloaded", "일시적으로")]
        for status, error_status, message, expected in cases:
            fake = FakeAPI(status=status, error_status=error_status, error_message=message)
            with self.subTest(status=status), patch.object(app.genai, "Client", fake.factory), \
                 self.assertRaisesRegex(app.AppError, expected):
                app.analyze_materials("test-key", self.pres, self.ref, "rubric")

    def test_malformed_json_and_network_errors_are_readable(self):
        def broken(request):
            return httpx.Response(200, json={"candidates": [{"finishReason": "STOP",
                "content": {"role": "model", "parts": [{"text": "{not json"}]}}]})

        def offline(request):
            raise httpx.ConnectError("offline", request=request)

        def slow(request):
            raise httpx.ReadTimeout("slow", request=request)

        for handler, expected in [(broken, "형식"), (offline, "연결"), (slow, "시간")]:
            fake = FakeAPI()
            fake.handler = handler
            with self.subTest(expected=expected), patch.object(app.genai, "Client", fake.factory), \
                 self.assertRaisesRegex(app.AppError, expected):
                app.call_ai("test-key", app.REVISION_PROMPT, {"x": 1}, app.RevisionComparison)

    def test_generation_config_per_model_family(self):
        with patch.object(app, "MODEL", "gemini-3.8-flash"), patch.object(app, "THINKING_LEVEL", "medium"):
            config = app.generation_config("system", app.Analysis)
        self.assertEqual(config.thinking_config.thinking_level.value.lower(), "medium")
        self.assertIsNone(config.temperature)
        self.assertEqual(config.response_json_schema["title"], "Analysis")
        with patch.object(app, "MODEL", "gemini-2.5-flash"):
            config = app.generation_config("system", app.Analysis)
        self.assertIsNone(config.thinking_config)
        self.assertEqual(config.temperature, 0.2)

    def test_key_and_model_settings(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": " gem ", "GOOGLE_API_KEY": "google"}):
            self.assertEqual(app.configured_api_key(), "gem")
        with patch.dict("os.environ", {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": "google"}):
            self.assertEqual(app.configured_api_key(), "google")
        with patch.dict("os.environ", {"GEMINI_MODEL": " gemini-x "}):
            self.assertEqual(app._setting("GEMINI_MODEL", app.DEFAULT_MODEL), "gemini-x")
        with patch.dict("os.environ", {"GEMINI_MODEL": ""}):
            self.assertEqual(app._setting("GEMINI_MODEL", app.DEFAULT_MODEL), app.DEFAULT_MODEL)

    def test_archive_keeps_model_and_old_archives_still_load(self):
        run = app.make_demo_run()
        run["model"] = "gemini-test-model"
        data = app.export_practice(run)
        self.assertEqual(app.import_practice(data)["model"], "gemini-test-model")
        self.assertIn("분석 모델: gemini-test-model", app.practice_report(run))
        old = json.loads(data)
        old.pop("model")
        self.assertIsNone(app.import_practice(json.dumps(old).encode())["model"])

    def test_client_uses_timeout_and_limited_retry(self):
        with patch.object(app.genai, "Client") as client:
            app.make_client("key")
        options = client.call_args.kwargs["http_options"]
        self.assertEqual(client.call_args.kwargs["api_key"], "key")
        self.assertEqual(options.timeout, app.REQUEST_TIMEOUT_MS)
        self.assertEqual(options.retry_options.attempts, 2)


def make_image_pdf(pages=1):
    """텍스트 층이 없는 스캔 PDF fixture (Pillow로 이미지만 담는다)."""
    from PIL import Image, ImageDraw
    images = []
    for n in range(pages):
        image = Image.new("RGB", (600, 400), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle([50, 300 - 100 * (n + 1), 150, 300], fill="black")
        draw.text((50, 320), f"Accuracy {80 + n}%", fill="black")
        images.append(image)
    buffer = io.BytesIO()
    images[0].save(buffer, format="PDF", save_all=True, append_images=images[1:])
    return buffer.getvalue()


class VisualTests(unittest.TestCase):
    def reading_handler(self, fake, pages):
        def handler(request):
            data = json.loads(request.content)
            fake.requests.append(data)
            body = {"pages": [{"location": page, "kind": "그래프·차트",
                               "content": f"막대 그래프: Accuracy {79 + page}% (y축 단위 %)"} for page in pages]}
            return httpx.Response(200, json={"candidates": [{"finishReason": "STOP",
                "content": {"role": "model", "parts": [{"text": json.dumps(body, ensure_ascii=False)}]}}]})
        return handler

    def test_scanned_pdf_is_accepted_but_needs_interpretation(self):
        document = app.extract_document("scan.pdf", make_image_pdf(2), presentation=True)
        self.assertEqual(document.visual_pages, (1, 2))
        self.assertFalse(document.has_content())
        self.assertTrue(all("AI 이미지 해석" in w for w in document.warnings))
        ref = app.extract_document("r.txt", REFERENCE)
        with patch.object(app.genai, "Client") as client, self.assertRaisesRegex(app.AppError, "AI 이미지 해석"):
            app.analyze_materials("test-key", document, ref, app.DEFAULT_RUBRIC)
        client.assert_not_called()

    def test_text_pdf_without_figures_is_not_flagged(self):
        self.assertEqual(app.extract_document("p.pdf", PRESENTATION).visual_pages, ())

    def test_interpretation_sends_page_images_and_enables_citations(self):
        data = make_image_pdf(2)
        document = app.extract_document("scan.pdf", data, presentation=True)
        fake = FakeAPI()
        fake.handler = self.reading_handler(fake, [1, 2, 9])  # 9페이지는 요청하지 않았으므로 버린다
        with patch.object(app.genai, "Client", fake.factory):
            result = app.interpret_visual_pages("test-key", document, data)
        parts = fake.requests[0]["contents"][0]["parts"]
        images = [p for p in parts if "inlineData" in p]
        self.assertEqual(len(images), 2)
        self.assertEqual(images[0]["inlineData"].get("mimeType", images[0]["inlineData"].get("mime_type")), "image/jpeg")
        self.assertIn(app.VISUAL_PROMPT, fake.requests[0]["systemInstruction"]["parts"][0]["text"])
        self.assertEqual([s.location for s in result.segments if s.visual], [1, 2])
        self.assertEqual(result.pending_visual_pages(), [])
        self.assertTrue(result.has_content())
        citation = app.Citation(location=1, quote="Accuracy 80%")
        app.validate_citation(citation, result)
        self.assertTrue(app.cites_visual(citation, result))
        self.assertIn("visual", result.payload()["segments"][0])
        with self.assertRaises(app.AppError):
            app.interpret_visual_pages("test-key", result, data)  # 더 해석할 페이지 없음

    def test_interpreted_document_survives_archive(self):
        data = make_image_pdf(1)
        fake = FakeAPI()
        fake.handler = self.reading_handler(fake, [1])
        with patch.object(app.genai, "Client", fake.factory):
            pres = app.interpret_visual_pages("test-key", app.extract_document("scan.pdf", data, presentation=True), data)
        ref = app.extract_document("r.txt", REFERENCE)
        finding = app.Finding(category="수치 불일치", presentation=app.Citation(location=1, quote="Accuracy 80%"),
                              reference=app.Citation(location=3, quote="Accuracy is 80%."), explanation="이미지 해석 기반", suggestion="확인")
        run = {"id": "x", "presentation": pres, "reference": ref, "rubric": app.DEFAULT_RUBRIC,
               "analysis": app.Analysis(summary="s", findings=[finding], limitations=[]), "questions": None,
               "history": {}, "followups": {}}
        restored = app.import_practice(app.export_practice(run))
        self.assertEqual(restored["presentation"].segments[0].visual, pres.segments[0].visual)
        self.assertIn("(AI 이미지 해석)", app.practice_report(run))

    def test_screen_flow_interprets_scanned_presentation(self):
        fake = FakeAPI()
        fake.handler = self.reading_handler(fake, [1])
        files = {"presentation_file": Upload("scan.pdf", make_image_pdf(1)), "reference_file": Upload("r.txt", REFERENCE)}
        with patch.object(app, "configured_api_key", return_value="test-key"), \
             patch.object(app.st.delta_generator.DeltaGenerator, "file_uploader", side_effect=lambda *a, **kw: files.get(kw["key"])), \
             patch.object(app.genai, "Client", fake.factory):
            at = AppTest.from_string("from app import main\nmain()").run()
            ScreenTests.click(at, "자료 추출·미리보기")
            self.assertTrue(any("AI 이미지 해석" in e.value for e in at.error))
            ScreenTests.click(at, "AI 이미지 해석")
            self.assertEqual(len(fake.requests), 1)
            self.assertFalse(at.error)
            self.assertTrue(at.session_state["prepared"]["presentation"].segments[0].visual)
            self.assertFalse(any(b.label == "AI 이미지 해석" for b in at.button))

    def test_missing_key_does_not_render_or_call(self):
        data = make_image_pdf(1)
        document = app.extract_document("scan.pdf", data, presentation=True)
        with patch.object(app.genai, "Client") as client, self.assertRaises(app.AppError):
            app.interpret_visual_pages(" ", document, data)
        client.assert_not_called()


class FakeOpenAI:
    """OpenAI SDK의 실제 요청 생성/구조화 출력 파싱을 실행하고 네트워크만 대체한다."""
    def __init__(self, status=200, finish_reason="stop", refusal=False):
        self.status, self.finish_reason, self.refusal = status, finish_reason, refusal
        self.requests, self.clients = [], []

    def handler(self, request):
        data = json.loads(request.content)
        self.requests.append({"url": str(request.url), "auth": request.headers.get("authorization"), "body": data})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "fake", "type": "test"}})
        body = body_for(data["messages"][0]["content"], len(self.requests))
        return httpx.Response(200, json={"id": "c", "object": "chat.completion", "created": 0, "model": data["model"],
            "choices": [{"index": 0, "finish_reason": self.finish_reason, "message": {"role": "assistant",
                "content": None if self.refusal else json.dumps(body, ensure_ascii=False),
                "refusal": "no" if self.refusal else None}}]})

    def factory(self, config):
        kwargs = {"api_key": config.api_key, "max_retries": 0,
                  "http_client": httpx.Client(transport=httpx.MockTransport(self.handler))}
        if config.provider == "compatible":
            kwargs["base_url"] = config.base_url
        return app.openai.OpenAI(**kwargs)


class FakeAnthropic:
    """Anthropic SDK(httpx2 기반)의 messages.parse 경로를 실행하고 네트워크만 대체한다."""
    def __init__(self, status=200, stop_reason="end_turn"):
        self.status, self.stop_reason = status, stop_reason
        self.requests = []

    def handler(self, request):
        data = json.loads(request.content)
        self.requests.append({"url": str(request.url), "body": data,
                              "key": request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")})
        if self.status != 200:
            return httpx2.Response(self.status, json={"type": "error", "error": {"type": "test_error", "message": "fake"}})
        system = data["system"] if isinstance(data["system"], str) else data["system"][0]["text"]
        body = body_for(system, len(self.requests))
        return httpx2.Response(200, json={"id": "msg_test", "type": "message", "role": "assistant", "model": data["model"],
            "content": [{"type": "text", "text": json.dumps(body, ensure_ascii=False)}],
            "stop_reason": self.stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})

    def factory(self, config):
        return app.anthropic.Anthropic(api_key=config.api_key, max_retries=0,
                                       http_client=httpx2.Client(transport=httpx2.MockTransport(self.handler)))


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.pres = app.extract_document("p.pdf", PRESENTATION)
        self.ref = app.extract_document("r.txt", REFERENCE)
        self.openai = app.AIConfig("openai", "sk-test", "gpt-5.5")
        self.claude = app.AIConfig("anthropic", "ant-test", "claude-opus-5-5")
        self.compatible = app.AIConfig("compatible", "other-key", "vendor/model-x", "https://llm.example.com/v1")

    def run_features(self, config):
        analysis = app.analyze_materials(config, self.pres, self.ref, app.DEFAULT_RUBRIC)
        run = {"presentation": self.pres, "reference": self.ref, "rubric": app.DEFAULT_RUBRIC, "analysis": analysis}
        questions = app.generate_questions(config, run)
        return app.evaluate_answer(config, run, questions.questions[0], "100 samples")

    def test_openai_features_with_real_sdk(self):
        fake = FakeOpenAI()
        with patch.object(app, "make_openai_client", fake.factory):
            feedback = self.run_features(self.openai)
        self.assertEqual(feedback.directness, 4)
        self.assertEqual(len(fake.requests), 3)
        for request in fake.requests:
            self.assertTrue(request["url"].startswith("https://api.openai.com/"))
            self.assertEqual(request["auth"], "Bearer sk-test")
            self.assertEqual(request["body"]["model"], "gpt-5.5")
            self.assertEqual(request["body"]["response_format"]["type"], "json_schema")
            self.assertFalse(request["body"]["store"])
        self.assertIn("100 samples", fake.requests[-1]["body"]["messages"][1]["content"])

    def test_compatible_uses_base_url_and_skips_openai_only_options(self):
        fake = FakeOpenAI()
        with patch.object(app, "make_openai_client", fake.factory):
            self.run_features(self.compatible)
        self.assertTrue(all(r["url"].startswith("https://llm.example.com/v1/") for r in fake.requests))
        self.assertTrue(all("store" not in r["body"] for r in fake.requests))
        with self.assertRaisesRegex(app.AppError, "base URL"):
            app.call_ai(app.AIConfig("compatible", "k", "m", "llm.example.com"), app.REVISION_PROMPT, {}, app.RevisionComparison)

    def test_claude_features_with_real_sdk(self):
        fake = FakeAnthropic()
        with patch.object(app, "make_anthropic_client", fake.factory):
            feedback = self.run_features(self.claude)
        self.assertEqual(feedback.logic, 4)
        self.assertEqual(len(fake.requests), 3)
        for request in fake.requests:
            self.assertEqual(request["key"], "ant-test")
            self.assertEqual(request["body"]["model"], "claude-opus-5-5")
            self.assertEqual(request["body"]["output_config"]["format"]["type"], "json_schema")
        self.assertIn("100 samples", fake.requests[-1]["body"]["messages"][0]["content"][-1]["text"])

    def test_provider_errors_are_readable(self):
        for status in [400, 401, 403, 404, 429, 500]:
            with self.subTest(provider="openai", status=status), \
                 patch.object(app, "make_openai_client", FakeOpenAI(status=status).factory), self.assertRaises(app.AppError):
                app.analyze_materials(self.openai, self.pres, self.ref, "rubric")
            with self.subTest(provider="anthropic", status=status), \
                 patch.object(app, "make_anthropic_client", FakeAnthropic(status=status).factory), self.assertRaises(app.AppError):
                app.analyze_materials(self.claude, self.pres, self.ref, "rubric")
        with patch.object(app, "make_anthropic_client", FakeAnthropic(status=404).factory), \
             self.assertRaisesRegex(app.AppError, "claude-opus-5-5"):
            app.analyze_materials(self.claude, self.pres, self.ref, "rubric")

    def test_refusal_and_truncation_per_provider(self):
        for fake in [FakeOpenAI(refusal=True), FakeOpenAI(finish_reason="length"), FakeOpenAI(finish_reason="content_filter")]:
            with patch.object(app, "make_openai_client", fake.factory), self.assertRaises(app.AppError):
                app.analyze_materials(self.openai, self.pres, self.ref, "rubric")
        for reason in ["refusal", "max_tokens"]:
            with patch.object(app, "make_anthropic_client", FakeAnthropic(stop_reason=reason).factory), self.assertRaises(app.AppError):
                app.analyze_materials(self.claude, self.pres, self.ref, "rubric")

    def test_image_interpretation_per_provider(self):
        data = make_image_pdf(1)
        document = app.extract_document("scan.pdf", data, presentation=True)
        fake = FakeOpenAI()
        with patch.object(app, "make_openai_client", fake.factory):
            result = app.interpret_visual_pages(self.openai, document, data)
        self.assertTrue(result.segments[0].visual)
        parts = fake.requests[0]["body"]["messages"][1]["content"]
        self.assertTrue(any(p["type"] == "image_url" and p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in parts))
        fake = FakeAnthropic()
        with patch.object(app, "make_anthropic_client", fake.factory):
            result = app.interpret_visual_pages(self.claude, document, data)
        self.assertTrue(result.segments[0].visual)
        blocks = fake.requests[0]["body"]["messages"][0]["content"]
        self.assertTrue(any(b["type"] == "image" and b["source"]["media_type"] == "image/jpeg" for b in blocks))

    def test_missing_settings_never_call_api(self):
        for config in [app.AIConfig("openai", " ", "gpt-5.5"), app.AIConfig("anthropic", "k", " ")]:
            with patch.object(app, "make_openai_client") as oa, patch.object(app, "make_anthropic_client") as an, \
                 self.assertRaises(app.AppError):
                app.analyze_materials(config, self.pres, self.ref, "rubric")
            oa.assert_not_called()
            an.assert_not_called()

    def test_config_hides_key_and_reads_provider_env(self):
        self.assertNotIn("sk-test", repr(self.openai))
        self.assertEqual(self.openai.label, "OpenAI · gpt-5.5")
        with patch.dict("os.environ", {"OPENAI_API_KEY": "from-env", "ANTHROPIC_API_KEY": ""}):
            self.assertEqual(app.configured_api_key("openai"), "from-env")
            self.assertEqual(app.configured_api_key("anthropic"), "")
        with patch.dict("os.environ", {"ANTHROPIC_MODEL": "claude-sonnet-5-5"}):
            self.assertEqual(app.default_model("anthropic"), "claude-sonnet-5-5")

    def test_sidebar_switches_provider_and_saves_label_not_key(self):
        fake = FakeOpenAI()
        files = {"presentation_file": Upload("p.pdf", PRESENTATION), "reference_file": Upload("r.txt", REFERENCE)}
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}), \
             patch.object(app.st.delta_generator.DeltaGenerator, "file_uploader", side_effect=lambda *a, **kw: files.get(kw["key"])), \
             patch.object(app, "make_openai_client", fake.factory):
            at = AppTest.from_string("from app import main\nmain()").run()
            at.selectbox(key="ai_provider").set_value("openai").run()
            self.assertEqual(at.selectbox(key="model_openai").value, "gpt-5.5")
            at.text_input(key="api_key_openai").set_value("sk-screen").run()
            ScreenTests.click(at, "자료 추출·미리보기")
            at.checkbox[0].check().run()
            ScreenTests.click(at, "자료 분석 시작")
            self.assertEqual(len(fake.requests), 1)
            self.assertEqual(fake.requests[0]["auth"], "Bearer sk-screen")
            run = at.session_state["run"]
            self.assertEqual(run["model"], "OpenAI · gpt-5.5")
            self.assertNotIn(b"sk-screen", app.export_practice(run))


class ScreenTests(unittest.TestCase):
    @staticmethod
    def click(at, label, index=0):
        [b for b in at.button if b.label == label][index].click().run()
        if at.exception:
            raise AssertionError(at.exception[0].message)

    def test_missing_key_and_missing_upload(self):
        with patch.object(app, "configured_api_key", return_value=""):
            at = AppTest.from_string("from app import main\nmain()").run()
            self.assertFalse(at.exception)
            self.click(at, "자료 추출·미리보기")
            self.assertIn("모두 업로드", at.error[0].value)

    def test_session_flow_feedback_history_and_invalidation(self):
        fake = FakeAPI()
        files = {"presentation_file": Upload("slides.pdf", PRESENTATION),
                 "reference_file": Upload("reference.txt", REFERENCE)}
        def upload(*args, **kwargs):
            return files.get(kwargs["key"])
        with patch.object(app, "configured_api_key", return_value=""), \
             patch.object(app.st.delta_generator.DeltaGenerator, "file_uploader", side_effect=upload), \
             patch.object(app.genai, "Client", fake.factory):
            at = AppTest.from_string("from app import main\nmain()").run()
            self.click(at, "자료 추출·미리보기")
            self.assertTrue(at.warning, [e.value for e in at.error])  # blank page is visible
            self.assertEqual(len(fake.requests), 0)  # preview needs no key/cost
            self.assertTrue(next(b for b in at.button if b.label == "자료 분석 시작").disabled)
            at.checkbox[0].check().run()
            self.click(at, "자료 분석 시작")
            self.assertIn("API 키", at.error[0].value)
            at.text_input(key="api_key_gemini").set_value("test-key").run()
            self.click(at, "자료 분석 시작")
            self.click(at, "예상 질문 3개 생성")
            self.assertEqual(len(fake.requests), 2)
            self.click(at, "답변 피드백 받기")
            self.assertIn("답변을 입력", at.error[0].value)
            self.assertEqual(len(fake.requests), 2)
            answer_box = next(t for t in at.text_area if t.label == "질문 1에 대한 내 답변")
            answer_box.set_value("100 samples")
            self.click(at, "답변 피드백 받기")
            self.assertEqual(len(fake.requests), 3)
            at.run()
            self.assertEqual(len(fake.requests), 3)  # rerun causes no API call
            self.assertEqual(len(at.session_state["run"]["history"][1]), 1)
            next(t for t in at.text_area if t.label == "질문 1에 대한 내 답변").set_value("100 randomly selected samples")
            self.click(at, "답변 피드백 받기")
            self.assertEqual(len(at.session_state["run"]["history"][1]), 2)
            at.text_area(key="rubric").set_value("새 심사기준").run()
            self.assertFalse(at.exception)
            old_id = at.session_state["run"]["id"]
            self.assertEqual(len(at.session_state["run"]["history"][1]), 2)
            self.assertNotIn("prepared", at.session_state)
            self.assertEqual(len(fake.requests), 5)  # second answer includes comparison
            self.click(at, "자료 추출·미리보기")
            at.checkbox[0].check().run()
            self.click(at, "자료 분석 시작")
            self.assertNotEqual(at.session_state["run"]["id"], old_id)
            self.assertIn(old_id, at.session_state["practice_runs"])
            files["reference_file"] = Upload("reference.txt", REFERENCE + b"\nnew evidence")
            at.run()
            self.assertIn("run", at.session_state)
            self.assertNotIn("prepared", at.session_state)


class ImprovementTests(unittest.TestCase):
    def setUp(self):
        self.pres = app.extract_document("p.pdf", PRESENTATION)
        self.ref = app.extract_document("r.txt", REFERENCE)
        self.run = {"id": "original", "presentation": self.pres, "reference": self.ref,
                    "rubric": app.DEFAULT_RUBRIC, "analysis": app.Analysis.model_validate(analysis_data()),
                    "questions": app.Questions.model_validate(questions_data()),
                    "history": {1: [{"answer": "100 samples", "feedback": app.Feedback.model_validate(feedback_data())}]}}

    def test_long_material_rejected_before_api(self):
        self.pres.segments[0] = app.Segment(1, "x" * (app.MAX_MATERIAL_BYTES + 1))
        with patch.object(app.genai, "Client") as client, self.assertRaises(app.AppError):
            app.analyze_materials("test-key", self.pres, self.ref, app.DEFAULT_RUBRIC)
        client.assert_not_called()

    def test_boundary_material_supports_questions_and_max_answer(self):
        base_size = app.json_bytes(app.base_payload(self.pres, self.ref, app.DEFAULT_RUBRIC))
        self.pres.segments[0] = app.Segment(1, self.pres.segments[0].text + "x" * (app.MAX_MATERIAL_BYTES - base_size))
        # Even an extremely long optional analysis explanation must not block B.
        self.run["analysis"].findings[0].explanation = "긴 설명" * 20_000
        fake = FakeAPI()
        with patch.object(app.genai, "Client", fake.factory):
            questions = app.generate_questions("test-key", self.run)
            question = questions.questions[0]
            question.intent += "x" * (app.MAX_QUESTION_BYTES - app.json_bytes(question.model_dump()))
            app.evaluate_answer("test-key", self.run, question, "😀" * 5_000)
        self.assertEqual(len(fake.requests), 2)
        for request in fake.requests:
            self.assertLessEqual(len((request["system"] + request["user"]).encode("utf-8")), app.MAX_REQUEST_BYTES)

    def test_partial_citation_failure_keeps_valid_findings(self):
        result = app.Analysis.model_validate(analysis_data())
        bad = result.findings[0].model_copy(deep=True)
        bad.presentation.location = 999
        result.findings.append(bad)
        result.summary = "UNVERIFIED SUMMARY"
        recovered = app.recover_analysis(result, self.pres, self.ref)
        self.assertEqual(len(recovered.findings), 1)
        self.assertNotIn("UNVERIFIED", recovered.summary)
        self.assertTrue(recovered.limitations[0].startswith("[부분 결과]"))
        app.validate_analysis(recovered, self.pres, self.ref)

    def test_all_rejected_does_not_report_clean(self):
        result = app.Analysis.model_validate(analysis_data())
        result.findings[0].reference = None
        recovered = app.recover_analysis(result, self.pres, self.ref)
        self.assertEqual(recovered.findings, [])
        self.assertIn("재확인", recovered.summary)
        self.assertTrue(recovered.limitations)

    def test_export_restore_roundtrip_and_no_key(self):
        self.run["api_key"] = "sk-should-never-export"
        data = app.export_practice(self.run)
        self.assertNotIn(b"sk-should-never-export", data)
        restored = app.import_practice(data)
        self.assertNotEqual(restored["id"], self.run["id"])
        self.assertEqual(restored["presentation"], self.pres)
        self.assertEqual(restored["history"], self.run["history"])
        self.assertEqual(restored["questions"], self.run["questions"])
        report = app.practice_report(restored)
        self.assertIn("100 samples", report)
        self.assertIn("80%", report)
        self.assertIn("직접성 4/5", report)

    def test_import_rejects_corruption_and_unknown_fields(self):
        original = json.loads(app.export_practice(self.run))
        invalid = [b"not json", b"[]"]
        for mutation in [lambda d: d.update(version=999),
                         lambda d: d.update(api_key="bad"),
                         lambda d: d["analysis"]["findings"][0]["presentation"].update(location=999),
                         lambda d: d["presentation"]["segments"][0].update(location=0),
                         lambda d: d["history"].update({"4": d["history"]["1"]}),
                         lambda d: d["history"]["1"][0]["feedback"].update(logic=100)]:
            data = json.loads(json.dumps(original))
            mutation(data)
            invalid.append(json.dumps(data).encode())
        for data in invalid:
            with self.subTest(size=len(data)), self.assertRaises(app.AppError):
                app.import_practice(data)

    def test_restore_in_fresh_screen_then_submit_answer(self):
        fake = FakeAPI()
        saved = Upload("practice.json", app.export_practice(self.run))
        def upload(*args, **kwargs):
            return saved if kwargs.get("key") == "saved_practice" else None
        with patch.object(app, "configured_api_key", return_value="test-key"), \
             patch.object(app.st, "file_uploader", side_effect=upload), \
             patch.object(app.st.delta_generator.DeltaGenerator, "file_uploader", side_effect=upload), \
             patch.object(app.genai, "Client", fake.factory):
            at = AppTest.from_string("from app import main\nmain()").run()
            ScreenTests.click(at, "기록 불러오기")
            self.assertEqual(len(fake.requests), 0)
            self.assertEqual(at.session_state["run"]["history"][1][0]["answer"], "100 samples")
            next(t for t in at.text_area if t.label == "질문 1에 대한 내 답변").set_value("100 randomly selected samples")
            ScreenTests.click(at, "답변 피드백 받기")
            self.assertEqual(len(fake.requests), 2)  # restored answer + revision comparison
            self.assertEqual(len(at.session_state["run"]["history"][1]), 2)

    def test_oversized_preview_blocks_paid_analysis(self):
        fake = FakeAPI()
        files = {"presentation_file": Upload("p.pdf", PRESENTATION),
                 "reference_file": Upload("r.txt", b"x" * 70_000)}
        limit = patch.object(app, "MAX_MATERIAL_BYTES", 60_000)
        limit.start()
        self.addCleanup(limit.stop)
        with patch.object(app, "configured_api_key", return_value="test-key"), \
             patch.object(app.st.delta_generator.DeltaGenerator, "file_uploader", side_effect=lambda *a, **kw: files.get(kw["key"])), \
             patch.object(app.genai, "Client", fake.factory):
            at = AppTest.from_string("from app import main\nmain()").run()
            ScreenTests.click(at, "자료 추출·미리보기")
            self.assertTrue(any(f"{app.MAX_MATERIAL_BYTES:,}" in e.value for e in at.error))
            at.checkbox[0].check().run()
            self.assertTrue(next(b for b in at.button if b.label == "자료 분석 시작").disabled)
            self.assertEqual(fake.requests, [])


if __name__ == "__main__":
    unittest.main()
