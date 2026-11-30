# Ledger data

This folder holds your budget ledger: `config.json` (the ceiling) and one file per row in `rows/`. The code and the
commands are described in [docs/LEDGER.md](../docs/LEDGER.md). Quick start:

```
python -m studygate.ledger init --ceiling 20
python -m studygate.ledger total
```

Rows are never edited after they are written. Do not edit them by hand; `python -m studygate.ledger check` reports a
broken row. `LEDGER.md` here is written by `python -m studygate.ledger render`. Keep this folder in git: it is the
record of what was spent.
