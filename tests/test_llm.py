import io

from docintel import llm


def test_generate_returns_the_model_answer(monkeypatch):
    def fake_urlopen(request, timeout):
        return io.BytesIO(b'{"message": {"content": " Hello "}}')

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    assert llm.generate("rules", "question") == "Hello"