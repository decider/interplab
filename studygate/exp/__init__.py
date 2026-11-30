"""The experiment framework: typed study specs that are validated before anything runs, an ops library behind the
order format, one compute interface (a local CPU backend and the GPU pool), one evaluator shape, the experiment
lifecycle and per-study records. Read ``docs/ARCHITECTURE.md`` first.

    python -m studygate.exp validate studies/<id>/study.json
"""
