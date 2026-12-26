from docintel.rag import NO_ANSWER, answer


class FakeStore:
    def __init__(self, score):
        self.score = score

    def search(self, query, k):
        return [{"text": "Robots walk.", "score": self.score}]


def test_low_scores_are_refused_without_calling_the_llm():
    def forbidden_llm(system, user):
        raise AssertionError("The LLM must not be called")

    result = answer("question", FakeStore(0.1), llm=forbidden_llm)

    assert result["answer"] == NO_ANSWER
    assert result["sources"] == []


def test_answer_keeps_its_sources():
    result = answer("question", FakeStore(0.9), llm=lambda s, u: "They walk [1].")

    assert result["answer"] == "They walk [1]."
    assert len(result["sources"]) == 1