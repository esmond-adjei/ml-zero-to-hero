# AI policy

This repository exists so that **a human learns** machine learning by doing it. If an AI writes the code or the notes, the learning doesn't happen. That's why the policy is strict.

## AI may

- Reorder, add, remove or rebalance modules in the curriculum.
- Find and suggest resources: papers, book chapters, lectures, blog posts, datasets.
- Fix broken links, typos and formatting in the **curriculum** files (`README.md`, `modules/*/README.md`).
- Add or adjust **templates** in `modules/*/exercises/`, keeping to the template rule below.
- Point to *where* something is explained ("section 3.2 of the paper", "chapter 6 of UDL").

## AI must not

- Write, complete, fix, refactor, review or debug code in `workspace/`.
- Write, edit or summarise notes in `workspace/` (including any `NOTES.md`).
- Put implementations, partial implementations, pseudocode for a solution, or step-by-step algorithm walkthroughs into templates or module READMEs.
- Explain a concept in its own words in place of a resource. Point to the resource.
- Generate tests that encode a reference implementation. Graduation criteria are stated in prose and **you** write the checks.
- Log sessions, tick progress boxes or edit `progress/log.csv` for you.

## The template rule

A template contains, at most:

- file, class and function **names**
- **signatures** with type hints
- a **one-line** docstring giving input/output types and shapes, or a tiny input → output example
- `raise NotImplementedError` as the body

It never contains the logic.

## If you're tempted

When you're stuck, use this order: re-read the resource, re-read the paper, work it out on paper, gradient-check it, print shapes, then step away and come back. Searching the web and reading **human-written** material is fine. Copy-pasting isn't: type it yourself and make sure you understand it.
