# Module 14: Tokenization (BPE)

> **Landmark paper:** Rico Sennrich, Barry Haddow & Alexandra Birch (2015), [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909), ACL 2016

**The story.** Word-level models choke on words they've never seen, and character-level models make sequences painfully long. Sennrich et al. borrowed a 1994 data-compression algorithm, **byte-pair encoding**: start from characters and repeatedly merge the most frequent adjacent pair. Common words become single tokens, rare words split into meaningful pieces, and nothing is ever out of vocabulary. GPT-2 moved BPE onto raw **bytes**, and that's still how almost every LLM reads text. Many LLM oddities (bad arithmetic, trouble spelling, trailing-space bugs) are tokenizer artefacts. In this module you build a GPT-2-style tokenizer.

**Prerequisites:** 06 (and Python string/bytes handling).
**Toolbox:** Python stdlib, `regex` (for Unicode categories; add `"llm"` to `default-groups` in `pyproject.toml`, then `uv sync`), `numpy`. `tiktoken` only to **compare** against at the end.

## Learning path (basic → advanced)

1. **Text → numbers:** characters, words and subwords, and the vocabulary-size vs sequence-length trade-off.
2. **Unicode and UTF-8:** code points vs bytes, and why byte-level avoids unknown tokens.
3. **The BPE training loop:** count pairs → merge the most frequent → repeat.
4. **Encoding new text** by applying merges in learned order; decoding back to bytes.
5. **Pre-tokenisation with a regex:** why GPT-2 stops merges across word/number/punctuation boundaries.
6. **Special tokens** (`<|endoftext|>`) and how they bypass the merges.
7. **Efficiency:** incremental pair counting, and why naive training is slow.
8. **Tokenizer artefacts:** digits, whitespace, non-English text, "SolidGoldMagikarp".
9. **Alternatives:** WordPiece, Unigram LM (SentencePiece).

## Reading the paper

- Pass 1: abstract, intro, and the examples of segmented rare words.
- Pass 2: **section 3.2 (byte pair encoding)**. The paper includes a tiny reference snippet, Algorithm 1. **Implement your own first**, then read Algorithm 1 and compare.
- Then read **section 2.2 ("Input Representation") of the GPT-2 paper** ([PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)) to see why bytes instead of Unicode characters.

## Additional resources

- Andrej Karpathy, [*Let's build the GPT Tokenizer*](https://www.youtube.com/watch?v=zduSFxRajkE). Watch, then close.
- Hugging Face course, [*Byte-Pair Encoding tokenization*](https://huggingface.co/learn/llm-course/chapter6/5)
- Kudo & Richardson (2018), [*SentencePiece*](https://arxiv.org/abs/1808.06226); Kudo (2018), [*Subword Regularization* (Unigram LM)](https://arxiv.org/abs/1804.10959)
- Find the GPT-2 pre-tokenisation regex in OpenAI's [`gpt-2/src/encoder.py`](https://github.com/openai/gpt-2/blob/master/src/encoder.py) and work out what each alternative in it matches.
- [The Absolute Minimum Every Software Developer Must Know About Unicode](https://tonsky.me/blog/unicode/)

## Exercises

| File | You build |
|---|---|
| `bpe.py` | Pair counting, merge, a basic byte-level `BPETokenizer` (train / encode / decode / save / load) |
| `regex_tokenizer.py` | GPT-2-style tokenizer with regex pre-tokenisation and special tokens |
| `analysis.py` | Compression ratio, token-length histograms, tokenizer comparison |

## Graduation challenge

- [ ] Round trip: `decode(encode(s)) == s` for 1,000 random strings including emoji, Chinese, code and whitespace runs.
- [ ] Train a vocab of 4,096 on Tiny Shakespeare (or TinyStories). Report compression (bytes per token) and list the 30 longest learned tokens.
- [ ] Your regex tokenizer **never** merges across the pre-tokenisation boundaries. Write a test that proves it.
- [ ] Compare token counts with `tiktoken`'s `gpt2` encoding on English prose, Python code, numbers, and a non-English language. Explain the differences.
- [ ] Training on ~1 MB of text finishes in under 2 minutes.

## Feynman checks

1. Why does byte-level BPE never produce an "unknown" token?
2. Why does GPT-2 pre-split text with a regex before BPE?
3. Why are LLMs bad at counting letters in a word? Answer in terms of tokens.
4. How does vocabulary size trade against sequence length, and what does each cost in the model?

## Stretch

- Load the real GPT-2 `vocab.bpe`/`encoder.json` merges into your tokenizer and match `tiktoken` exactly on a large text.
- Implement a Unigram LM tokenizer.
