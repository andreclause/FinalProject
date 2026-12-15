"""
fmt.py — the ways a number is allowed to be written.

Warnings, explanations and the number-checker all import these same functions, so a
number is written one way when it is made and checked against the same ways when it
is verified. If you add a style here, the checker accepts it everywhere at once.
"""


def pct(value: float) -> str:
    """0.153 -> '15.3%'."""
    return f"{value * 100:.1f}%"


def pct0(value: float) -> str:
    """0.15 -> '15%'."""
    return f"{value * 100:.0f}%"


def dec1(value: float) -> str:
    """12.34 -> '12.3'."""
    return f"{value:.1f}"


def dec2(value: float) -> str:
    """1.234 -> '1.23'."""
    return f"{value:.2f}"


def dec3(value: float) -> str:
    """0.0804 -> '0.080'."""
    return f"{value:.3f}"


def signed(value: float) -> str:
    """0.12 -> '+0.12', -0.3 -> '-0.30'."""
    return f"{value:+.2f}"


def money(value: float) -> str:
    """12.3456 -> '$12.35' (the checker reads the number after the $)."""
    return f"${value:,.2f}"


def lev(value: float) -> str:
    """1.5 -> '1.5x'."""
    return f"{value:.1f}x"


def whole(value: float) -> str:
    """1234 -> '1,234'."""
    return f"{value:,.0f}"


def plain(value: float) -> str:
    """0.15 -> '0.15', 2.0 -> '2' (Python's general format)."""
    return f"{value:g}"


STYLES = [pct, pct0, dec1, dec2, dec3, signed, lev, whole, plain]


def renderings(value: float) -> set:
    """Every accepted way to write `value`, including its absolute value (a text
    may say 'fell by 0.12' for -0.12)."""
    forms = set()
    for number in (value, abs(value)):
        for style in STYLES:
            forms.add(style(number))
    return forms
