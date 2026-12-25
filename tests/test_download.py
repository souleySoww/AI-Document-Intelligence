import io

import pytest

from docintel import download


def test_is_pdf_checks_the_signature():
    assert download.is_pdf(b"%PDF-1.7 content")
    assert not download.is_pdf(b"<html>Error</html>")


def test_invalid_response_is_not_saved(tmp_path, monkeypatch):
    def fake_urlopen(request, timeout):
        return io.BytesIO(b"<html>Error</html>")

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    destination = tmp_path / "paper.pdf"

    with pytest.raises(ValueError):
        download.download_pdf("https://arxiv.org/pdf/0000.00000", destination)

    assert not destination.exists()