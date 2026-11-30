# Contributing

Break-it reports are the most useful contribution: a study spec, a command or a file that gets past a check it should
not. Open an issue, or for a security problem follow [SECURITY.md](SECURITY.md).

This is a small project. There is no support promise and no release schedule. A pull request may wait or be declined.

## Run the tests

Set up as in the README (Python 3.12, CPU torch), then from the kit root:

```
export INTERPLAB_TEST=1
python -m pytest -q -n 4 tests
```

They need no GPU, no network and no key. `python -m pytest -q -n 4 -m "not slow" tests` skips the slowest.

## Rules

- One idea per file. A new check goes in its own function with its own test.
- Every change has a CPU test. A change to a check has a test that shows the refusal.
- Say plainly what a check does not stop. If you add or close a way around a check, change [docs/LIMITS.md](docs/LIMITS.md)
  in the same pull request.
- Keep documents in plain English. `tests/test_docs_commands.py` checks that every command, flag and file a document names exists.
- `AGENTS.md` and `CLAUDE.md` are the same file: edit `AGENTS.md`, then run `cp AGENTS.md CLAUDE.md`.
- Never put a key, a token, a person's name or an email address in a file or a test.

## License

By contributing, you agree that your contribution is licensed under the MIT license in [LICENSE](LICENSE).
