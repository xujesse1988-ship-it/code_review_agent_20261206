from __future__ import annotations

from eval import py_mutants as pm


def edits(op: str, text: str) -> list[tuple[int, list[str], list[str]]]:
    return [edit for _, edit in pm.generate(text, [op])]


def changed(op: str, text: str) -> list[tuple[int, str]]:
    """(line, new text) for single-line edits."""
    return [(n, new[0]) for n, _, new in edits(op, text)]


def test_off_by_one_flips_comparisons_and_drops_plus_minus_one():
    text = (
        "def f(a, page, size, n):\n"
        "    if a > 100 and n <= 3:\n"
        "        return items[(page - 1) * size]\n"
        "    return range(n + 1), (page.no - 1) * size, n - 1.0, n + True\n"
    )
    assert changed("off_by_one", text) == [
        (2, "    if a > 100 and n < 3:"),
        (2, "    if a >= 100 and n <= 3:"),
        (3, "        return items[page * size]"),  # not (page) * size
        (4, "    return range(n + 1), page.no * size, n - 1.0, n + True"),
        (4, "    return range(n), (page.no - 1) * size, n - 1.0, n + True"),  # a call keeps its parentheses
    ]


def test_messages_are_left_alone():
    text = (
        "def f(n, log):\n"
        "    logger.info('n > %d', n > 1)\n"
        "    print(n - 1)\n"
        "    msg = f'{n - 1} left'\n"
        "    if n < 0:\n"
        "        raise ValueError(n - 1)\n"
        "    assert n >= 0, n\n"
    )
    assert changed("off_by_one", text) == [(5, "    if n <= 0:")]


def test_negate_condition_only_in_conditions():
    text = (
        "def f(a, b, xs):\n"
        "    same = a == b\n"
        "    if a == b and not xs:\n"
        "        return [x for x in xs if x is not None]\n"
        "    while a in xs or b not in xs:\n"
        "        a = b if not (a and b) else a\n"
        "    return a != b\n"
    )
    assert changed("negate_condition", text) == [
        (3, "    if a != b and not xs:"),
        (3, "    if a == b and xs:"),
        (3, "    if a == b or not xs:"),
        (4, "        return [x for x in xs if x is None]"),
        (5, "    while a in xs and b not in xs:"),
        (5, "    while a in xs or b in xs:"),
        (5, "    while a not in xs or b not in xs:"),
        (6, "        a = b if (a and b) else a"),
        (6, "        a = b if not (a or b) else a"),
        (7, "    return a == b"),
    ]  # line 2 is an assignment, not a condition


def test_missing_null_check_deletes_guards_that_leave():
    text = (
        "def get(repo, run_id, items):\n"
        "    run = repo.find(run_id)\n"
        "    if run is None:\n"
        "        raise NotFoundError(run_id)\n"
        "    if not items:\n"
        "        return []\n"
        "    if run.status == 'done':\n"
        "        return run\n"
        "    if run.owner is None:\n"
        "        run.owner = 'x'\n"
        "    return run\n"
        "\n"
        "\n"
        "def only(x):\n"
        "    if x is None:\n"
        "        return 0\n"
    )
    assert edits("missing_null_check", text) == [
        (3, ["    if run is None:", "        raise NotFoundError(run_id)"], []),
        (5, ["    if not items:", "        return []"], []),
    ]  # not the status check, not a guard that does not leave, not a function's only statement


def test_unused_result_reads_the_field_from_an_older_object():
    text = (
        "class S:\n"
        "    def update(self, run, data):\n"
        "        check(run.status, data['name'])\n"
        "        saved = self.repo.save(run, data)\n"
        "        return saved.status, saved['name'], saved.touch(), self.x\n"
        "\n"
        "    def other(self, run):\n"
        "        fresh = load(run.id)\n"
        "        fresh = 2\n"
        "        return fresh.id\n"
    )
    assert changed("unused_result", text) == [
        (5, "        return run.status, saved['name'], saved.touch(), self.x"),
        (5, "        return saved.status, data['name'], saved.touch(), self.x"),
    ]  # fresh is assigned again before it is read


def test_wrong_default():
    text = (
        "from dataclasses import dataclass\n"
        "\n"
        "@dataclass\n"
        "class Policy:\n"
        "    max_retries: int = 3\n"
        "    enabled: bool = True\n"
        "    name: str = 'x'\n"
        "\n"
        "def page(q, limit=50, *, strict=False):\n"
        "    size = q.get('size', 20) or 1\n"
        "    return q.get('page') or 0\n"
    )
    assert changed("wrong_default", text) == [
        (5, "    max_retries: int = 1"),
        (6, "    enabled: bool = False"),
        (9, "def page(q, limit=25, *, strict=False):"),
        (9, "def page(q, limit=50, *, strict=True):"),
        (10, "    size = q.get('size', 10) or 1"),
        (10, "    size = q.get('size', 20) or 0"),
        (11, "    return q.get('page') or 1"),
    ]  # not the string field


def test_columns_count_characters_not_bytes():
    text = "def f(n):\n    名字 = '价格'; return n <= 3\n"
    assert changed("off_by_one", text) == [(2, "    名字 = '价格'; return n < 3")]


def test_a_file_that_does_not_parse_has_no_mutants():
    assert pm.generate("def f(:\n", list(pm.OPERATORS)) == []
