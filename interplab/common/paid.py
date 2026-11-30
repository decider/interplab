"""The typed flag every paid route needs.

A command that can rent a paid GPU (``--backend lambda``) refuses unless the user also passes ``--experimental``.
The check runs first, before any ledger read or network call. ``add_flag`` adds the option to a parser;
``require`` raises the refusal; ``problem`` returns it as text (for callers that print and return 1).

A test run (``INTERPLAB_TEST=1``) is refused on every paid route, flag or no flag: it would rent a GPU to run the
tiny test model, which costs money and gives no result.
"""
import os

FLAG = "--experimental"

REFUSAL = ("paid GPU routes are experimental, Lambda has no provider-side spending limit we could find, and a dead "
           "laptop leaves the GPU billing; read docs/LIMITS.md, then add --experimental")


def add_flag(parser):
    parser.add_argument("--experimental", action="store_true",
                        help="required for any paid GPU route (--backend lambda): paid routes are experimental; "
                             "read docs/LIMITS.md first")


TEST_REFUSAL = ("INTERPLAB_TEST=1 is set, so a paid GPU would only run the tiny test model: it would cost money and give no "
                "result. Test for free with --backend local or pool-local, or unset INTERPLAB_TEST for a real run")


def test_problem():
    """The refusal text under ``INTERPLAB_TEST=1`` (``interplab.common.design.is_test``), else None."""
    return TEST_REFUSAL if os.environ.get("INTERPLAB_TEST") == "1" else None


def problem(experimental):
    """The refusal text for a paid route: a test run (``test_problem``), or ``experimental`` not set. None when it may go on."""
    return test_problem() or (None if experimental else REFUSAL)


def require(experimental):
    """Raise ``SystemExit`` with the refusal unless ``experimental`` is true and this is not a test run."""
    msg = problem(experimental)
    if msg:
        raise SystemExit("refused: " + msg)
