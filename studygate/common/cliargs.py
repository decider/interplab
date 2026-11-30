"""Argument types shared by the kit's command lines.

``amount``: a number option (money, minutes, seconds, megabytes) that is finite and 0 or more. Python reads "nan" and
"inf" as numbers, and every comparison with NaN is false: `--max-usd nan` would pass an "is it over the cap" check, and
`--wait-capacity nan` would pass "is it above 0" and then never time out. So they are refused where the option is read.
"""
import argparse
import math


def amount(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} must be a number of 0 or more (not NaN, not infinity)")
    return value
