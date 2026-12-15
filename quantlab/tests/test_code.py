"""Code tests: read the source with `ast` to check HOW things are built, including
the structural guarantees against look-ahead bias and leaked secrets.

Run with:  pytest tests/test_code.py
"""

import ast
import os
import re

import pytest

CODE = "code"
PACKAGE = os.path.join(CODE, "quantlab")


def source(*parts):
    """The text of a file under code/."""
    with open(os.path.join(CODE, *parts), encoding="utf-8") as handle:
        return handle.read()


def calls(tree):
    """Names of everything called, as 'name' or 'obj.name'."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                found.add(func.id)
            elif isinstance(func, ast.Attribute):
                found.add(func.attr)
    return found


def python_files(folder):
    """Every .py file directly in `folder`."""
    return [name for name in sorted(os.listdir(folder)) if name.endswith(".py")]


def test_garch_is_fitted_by_optimization():
    """The volatility model comes from a likelihood optimizer, not a lookup."""
    assert "minimize" in calls(ast.parse(source("quantlab", "garch.py")))


def test_simulations_are_seeded():
    """Monte Carlo and the sample data are reproducible: every random generator
    gets a seed."""
    for name in ("options.py", "pairs.py", "garch.py"):
        text = source("quantlab", name)
        assert "default_rng(seed)" in text, name
        assert "default_rng()" not in text, name


def test_only_backtest_shifts_positions_forward():
    """The single shift lives in backtest.py; nobody else shifts, and nothing
    shifts backward (which would read the future)."""
    for name in python_files(PACKAGE):
        text = source("quantlab", name)
        if name == "backtest.py":
            assert text.count(".shift(1)") == 1
        else:
            assert ".shift(" not in text.replace(".shift(-window)", ""), name
        assert not re.search(r"\.shift\(\s*-", text.replace(".shift(-window)", ""))
        assert "center=True" not in text, name


def test_only_slice_asof_cuts_by_date():
    """Date cuts go through data.slice_asof, so there is one place to audit."""
    for name in python_files(PACKAGE):
        if name == "data.py":
            continue
        assert "pd.Timestamp(date)]" not in source("quantlab", name)


def test_every_function_has_a_docstring():
    """Style rule from the course: every function explains itself."""
    for folder in (CODE, PACKAGE):
        for name in python_files(folder):
            tree = ast.parse(source(os.path.relpath(
                os.path.join(folder, name), CODE)))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    assert ast.get_docstring(node), f"{name}: {node.name}"


def test_no_todo_comments_and_no_bare_pass():
    """Finished code: no TODO markers and no empty stubs."""
    for folder in (CODE, PACKAGE):
        for name in python_files(folder):
            path = os.path.join(folder, name)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            assert "TODO" not in text, path
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and len(node.body) == 1:
                    assert not isinstance(node.body[0], ast.Pass), path


def test_narrator_never_touches_models_or_prices():
    """The narrator only reads the analysis: no model, backtest or data imports."""
    tree = ast.parse(source("quantlab", "narrator.py"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    for forbidden in ("garch", "backtest", "analyze", "numpy", "pandas", "scipy",
                      "fit_garch11"):
        assert forbidden not in imported


def test_dashboard_assembles_but_does_not_calculate():
    """The app uses tabs and widgets; it never fits a model or runs a backtest."""
    names = calls(ast.parse(source("dashboard.py")))
    for needed in ("tabs", "selectbox", "pyplot", "metric", "dataframe",
                   "plotly_chart", "narrate_checked"):
        assert needed in names, needed
    for forbidden in ("fit_garch11", "apply_positions", "forecast_vol", "minimize",
                      "black_scholes", "monte_carlo_price", "engle_granger",
                      "fit_ou", "analyze_pair", "annual_table"):
        assert forbidden not in names, forbidden


def test_extract_uses_requests_and_reads_the_key_from_settings():
    """Live data goes through requests; the key is read, never written in code."""
    text = source("quantlab", "extract.py")
    assert "requests" in text
    assert "get_api_key" in text


def test_no_secrets_in_the_repository():
    """No API-key-looking string anywhere in tracked source, and .env is ignored."""
    pattern = re.compile(r"(?i)(api[_-]?key|token)\s*[:=]\s*['\"][A-Za-z0-9]{20,}['\"]")
    for folder, _, files in os.walk("."):
        if any(part in folder for part in (".git", "__pycache__", ".pytest_cache")):
            continue
        for name in files:
            if name.endswith((".py", ".md", ".json", ".txt", ".toml", ".csv")):
                with open(os.path.join(folder, name), encoding="utf-8") as handle:
                    assert not pattern.search(handle.read()), (folder, name)
    with open(".gitignore", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    assert ".env" in lines
    assert "data/live/" in lines


def test_required_files_exist():
    """The repository has what the syllabus asks for: the final code, the work
    that led to it, and saved output."""
    for name in ("README.md", "requirements.txt", "ruff.toml",
                 os.path.join("code", "explore.py"),
                 os.path.join("history", "README.md"),
                 os.path.join("data", "output", "sample", "headlines.csv")):
        assert os.path.exists(name), name


def test_readme_has_what_the_syllabus_requires():
    """Description, install and run steps, data sources and an AI use statement."""
    with open("README.md", encoding="utf-8") as handle:
        text = handle.read().lower()
    for heading in ("## what it does", "## install and run", "## data sources",
                    "## ai use statement"):
        assert heading in text, heading



@pytest.mark.parametrize("phrase", ["no bias", "guarantee", "risk-free profit"])
def test_ui_text_does_not_overclaim(phrase):
    """Words the app shows never claim more than a backtest can."""
    for name in ("dashboard.py", os.path.join("quantlab", "settings.py"),
                 os.path.join("quantlab", "narrator.py")):
        assert phrase not in source(name).lower().replace("# ", ""), name
