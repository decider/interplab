"""The typed flag every paid route needs.

A command that can rent a paid GPU (``--backend lambda``) refuses unless the user also passes ``--experimental``.
The check runs first, before any ledger read or network call. ``add_flag`` adds the option to a parser;
``require`` raises the refusal; ``problem`` returns it as text (for callers that print and return 1).
"""

FLAG = "--experimental"

REFUSAL = ("paid GPU routes are experimental, Lambda has no provider-side spending limit we could find, and a dead "
           "laptop leaves the GPU billing; read docs/LIMITS.md, then add --experimental")


def add_flag(parser):
    parser.add_argument("--experimental", action="store_true",
                        help="required for any paid GPU route (--backend lambda): paid routes are experimental; "
                             "read docs/LIMITS.md first")


def problem(experimental):
    """The refusal text when ``experimental`` is not set, else None."""
    return None if experimental else REFUSAL


def require(experimental):
    """Raise ``SystemExit`` with the refusal unless ``experimental`` is true."""
    msg = problem(experimental)
    if msg:
        raise SystemExit("refused: " + msg)
