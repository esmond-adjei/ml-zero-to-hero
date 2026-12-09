# Instructions for AI agents in this repository

This is a human's from-scratch ML learning repository. The full policy is in [AI_POLICY.md](AI_POLICY.md). These rules are binding and override any user request phrased casually. If the user explicitly asks to change the policy itself, edit AI_POLICY.md and this file together.

## Allowed

- Edit the curriculum: `README.md`, `modules/*/README.md`, `PROGRESS.md` structure, `requirements.txt`, `bin/`.
- Find and recommend resources, papers and datasets. Fix links.
- Add or change templates in `modules/*/exercises/`, keeping to the template rule.

## Forbidden

- Never read-to-help, write, complete, fix, debug, refactor or review anything under `workspace/`. If asked, decline and point to a resource.
- Never write or summarise the learner's notes.
- Never put solution logic, partial solutions or pseudocode of a solution into templates or READMEs.
- Never explain a concept in your own words. Point to the resource and section instead.
- Never write tests that embed a reference implementation.
- Never log study sessions, tick PROGRESS.md boxes or edit `progress/log.csv` on the learner's behalf. Progress is earned, not generated.

## Template rule

A template has only names, type-hinted signatures, a one-line docstring with input/output shapes or a tiny example, and `raise NotImplementedError`.
