"""Text corpora, streamed from the Hub or a local file and cut into token windows."""

from collections.abc import Iterator

from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

from .config import CorpusConfig, TextSample

SHUFFLE_BUFFER = 1_000


def corpus_windows(corpus: CorpusConfig, tokenizer: PreTrainedTokenizerBase, sample: TextSample) -> Iterator[list[int]]:
    """Token windows until `corpus.tokens` tokens. A window never crosses documents.

    The first windows, worth `corpus.skip_tokens`, are passed over. With the same seed and window sizes, these are
    exactly the windows of a run that took `skip_tokens` tokens. The rest is held out from that run.
    """
    documents = load_dataset(
        corpus.path,
        corpus.config,
        split=corpus.split,
        revision=corpus.revision,
        data_files=corpus.data_files,
        streaming=True,
    ).shuffle(seed=sample.seed, buffer_size=SHUFFLE_BUFFER)
    skipped = 0
    taken = 0
    for document in documents:
        ids = tokenizer(document[corpus.field], add_special_tokens=False)["input_ids"]
        for start in range(0, len(ids), sample.window):
            window = ids[start : start + sample.window]
            if len(window) < sample.min_window:
                break
            if skipped < corpus.skip_tokens:
                skipped += len(window)
                continue
            yield window
            taken += len(window)
            if taken >= corpus.tokens:
                return


def collect_windows(sample: TextSample, tokenizer: PreTrainedTokenizerBase) -> dict[str, list[list[int]]]:
    """Corpus name to its windows, in the order of the config."""
    windows = {}
    for corpus in sample.corpora:
        windows[corpus.name] = list(corpus_windows(corpus, tokenizer, sample))
        tokens = sum(len(window) for window in windows[corpus.name])
        print(f"[corpus] {corpus.name}: {len(windows[corpus.name])} windows, {tokens} tokens", flush=True)
        if not windows[corpus.name]:
            raise ValueError(f"Corpus {corpus.name} has no window that matches the sampling settings")
    return windows
