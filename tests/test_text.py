"""Batching, corpus windows and the HumanEval filter, without a download."""

import random

import pytest
import torch
from pydantic import ValidationError

import ranges.corpus as corpus_module
from ranges.batching import batches, longest_first, map_rows, padded, text_batches
from ranges.config import CorpusConfig, TextSample
from ranges.corpus import collect_windows
from ranges.prepared_text import EXCERPT_CHARACTERS, overlaps_humaneval, random_excerpt, word_runs

ROWS = [[1, 2], [3, 4, 5], [6]]


def test_padding_sides():
    ids, mask = padded(ROWS, pad_id=0, side="left")
    assert ids.tolist() == [[0, 1, 2], [3, 4, 5], [0, 0, 6]] and mask.tolist() == [[0, 1, 1], [1, 1, 1], [0, 0, 1]]
    assert padded(ROWS, pad_id=0)[0].tolist() == [[1, 2, 0], [3, 4, 5], [6, 0, 0]]


def test_map_rows_returns_results_in_input_order():
    batched = batches(ROWS, 0, 2, "cpu", order=longest_first(ROWS))
    assert map_rows(batched, lambda batch: batch.input_ids.sum(1).tolist()) == [3, 12, 6]


def test_read_positions_are_those_with_a_real_next_token():
    (batch,) = text_batches(ROWS, 0, 3, "cpu")
    assert batch.read.tolist() == [[True, False, False], [True, True, False], [False, False, False]]
    assert batch.next_tokens().tolist() == [2, 4, 5]
    assert [len(part.input_ids) for part in batch.micro_batches(2)] == [2, 1]
    assert torch.equal(torch.cat([part.read for part in batch.micro_batches(1)]), batch.read)


class FakeStream(list):
    def shuffle(self, seed, buffer_size):
        return self


def sample(**corpus) -> TextSample:
    return TextSample(corpora=[CorpusConfig(name="toy", path="toy", **corpus)], window=4, min_window=2)


@pytest.fixture
def toy_corpus(monkeypatch):
    """Two documents of 9 and 6 one-character tokens."""
    documents = FakeStream([{"text": "abcdefghi"}, {"text": "jklmno"}])
    monkeypatch.setattr(corpus_module, "load_dataset", lambda *args, **kwargs: documents)
    return lambda text, add_special_tokens: {"input_ids": list(text)}


def test_windows_never_cross_documents_and_drop_short_ends(toy_corpus):
    windows = collect_windows(sample(tokens=100), toy_corpus)["toy"]
    assert ["".join(window) for window in windows] == ["abcd", "efgh", "jklm", "no"]


def test_skipping_holds_out_exactly_the_windows_of_a_shorter_run(toy_corpus):
    first = collect_windows(sample(tokens=5), toy_corpus)["toy"]
    rest = collect_windows(sample(tokens=100, skip_tokens=5), toy_corpus)["toy"]
    assert first + rest == collect_windows(sample(tokens=100), toy_corpus)["toy"]


def test_an_empty_corpus_fails(toy_corpus):
    with pytest.raises(ValueError, match="toy"):
        collect_windows(sample(tokens=5, skip_tokens=100), toy_corpus)


def test_corpus_names_are_unique():
    corpus = CorpusConfig(name="twice", path="x", tokens=1)
    with pytest.raises(ValidationError, match="unique"):
        TextSample(corpora=[corpus, corpus])


def test_files_that_share_text_with_humaneval_are_dropped():
    problem = "one two three four five six seven eight nine ten eleven"
    row = dict(repo_name="someone/repo", path="a.py", content="x = 1")
    assert not overlaps_humaneval(row, word_runs(problem))
    assert overlaps_humaneval(row | {"path": "human-eval/human_eval.py"}, set())
    assert overlaps_humaneval(row | {"content": "# Two, three four five six seven eight nine ten: ELEVEN"}, word_runs(problem))


def test_excerpts_start_at_a_line():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(100))
    excerpt = random_excerpt(text, random.Random(3))
    assert excerpt.startswith("line ") and len(excerpt) == EXCERPT_CHARACTERS
