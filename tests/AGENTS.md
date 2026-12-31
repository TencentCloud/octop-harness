# Test Rules (`tests/`)

Scoped rules for `octop-harness` tests. Supplements root [AGENTS.md](../AGENTS.md).

## Running Tests

```bash
make test                                                                        # full suite with coverage
pytest tests/test_init.py::TestInitWorkspace::test_idempotent_second_call_skips -xvs  # single test
.venv/bin/python -m pytest -q                                                    # direct venv
```

## Conventions

- Mirror `src/octop_harness/` module layout (`tests/cli/`, `tests/test_config/`, `tests/test_protocols/`, `tests/slash/`, `tests/test_observability/`).
- Mock third-party SDKs — no network in tests (only `examples/` may hit real networks).
- Assert observable behavior, not private internals.
- Use raw strings for regex `match=r"..."` (`RUF043`).
- Guard POSIX-only behavior (bwrap, `chmod`, `/proc`) with `pytest.mark.skipif`; prefer `tmp_path` and `pathlib.Path` equality over hardcoded `/`-prefix strings.

See [pitfalls-and-testing.md](../docs/dev/pitfalls-and-testing.md) for the full list.
