# Branching, Release & PR Checklist (`octop-harness`)

## Change Checklist

1. **Read first:** docstring of the file you will change, neighboring implementations, related specs.
2. **Small steps:** one commit, one motive.
3. **Keep docstring and tests in sync:** if a signature / behavior changes, update docstring + tests together.
4. **New public APIs must:** be in `__all__` of `__init__.py`, have a docstring, be covered by tests, and be mentioned at least once in the README.
5. **Quality gate:** `make all` must be green (same as pre-commit). If a rule truly needs an exemption, add a per-file-ignore and comment **why**.
6. **CHANGELOG:** user-visible public behavior gets a line under `## [Unreleased]` in `CHANGELOG.md`.

## Branching & Release

```
feature/* ──PR──► develop ──► release/x.y.z ──PR──► main ──tag v*──► publish
hotfix/* ──PR──► main (+ tag) and ──PR──► develop
```

| Branch | Role |
|--------|------|
| `main` | Production source of truth; **default branch**; only release / hotfix merges; **only `v*` tags on `main` are production** |
| `develop` | Daily integration; **base for feature PRs** |
| `release/x.y.z` | Temporary freeze (version bump / CHANGELOG / README sync); **delete after ship** |
| `hotfix/*` | Emergency fix from `main`; merge to `main` and back to `develop` |

### Rules

- Never push `develop` directly onto `main` — ship via `release/*` → `main` (or hotfix → `main`) only. Do **not** bulk-merge `develop` → `main`; it forks history and breaks post-release sync.
- Never push directly to `main` or `develop` — always open a PR (GitHub branch protection).
- Merge `release/*` → `main` with a **merge commit** (not squash) so `main` stays reconcilable with `develop`.
- Release sequence: cut `release/*` from latest `develop` → PR into `main` → **tag `v*` on main tip only after merge** → delete `release/*` → Actions syncs `main` → `develop` (`sync-main-to-develop.yml`; opens `chore/sync-develop-after-*` on conflict / branch protection).
- Keep **`main` an ancestor of `develop`** after every release. Do not use legacy `head=main` → `develop` sync PRs.
- Do **not** push a production tag from a release/feature branch before it is on `main`.
- Hotfix: branch from `main`, PR to `main` (and tag if shipping), then PR into `develop`.
- Day-to-day feature work: branch from `develop`, open PR **into `develop`** (not `main`).
- Human detail: [CONTRIBUTING.md](../../CONTRIBUTING.md). Agent publish flow: `.cursor/skills/publish` / `.codebuddy/skills/publish`.
