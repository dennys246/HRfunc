# AGENTS.md

Instructions for any coding agent working on HRfunc: a Python library and NiceGUI desktop app that estimates
hemodynamic response functions (HRFs) and neural activity from fNIRS scans. Researchers publish results made with it,
so a silent wrong number is worse than a crash. This is the only instruction file. Don't add a `CLAUDE.md` or
`CLAUDE.local.md`: by default, Claude Code stops reading this file if one exists.

**This repository is public.** Never commit secrets, participant data, or anything from the owner's private notes
(last section).

## Commands

Run from the repo root. There is no CI, so the local run is the only gate.

```bash
pip install -e . && pip install pytest pytest-asyncio ruff   # once, in a virtual environment
python -m pytest -q                                          # everything, about 100 s; before every push
python -m pytest -q --ignore-glob='tests/test_gui_*.py'      # without the GUI tests
python -m pytest -q tests/test_gui_*.py                      # GUI tests only
python -m pytest -q tests/test_x.py -k name                  # one test
ruff check <files you changed>                               # the repo has old errors; add none
```

- The owner's checkout has a ready environment: `.venv-verify/bin/python`.
- **Tests must import your copy of the code.** Check with `python -c "import hrfunc; print(hrfunc.__file__)"`. An editable
  install points at one checkout; in another worktree, prefix commands with `PYTHONPATH="$PWD/src"`.
- Don't mass-format: no formatter is configured, and most files would change. There is no type-check setup.
- `test_estimation.py` and `test_localization.py` hold no test functions. They run a real estimation on import, even when
  deselected.
- Search with `git grep`. `tests/data/` can hold an ignored virtual environment.

## Layout

- `hrfunc.py` (`montage`, `preprocess_fnirs`) → `hrtree.py` (`tree`, `HRF`) → `hrhash.py`. `_utils.py` must import none of them.
- `observer.py` and `io/` import no other HRfunc module. `viz/` may import `spatial/`; `spatial/` imports only itself.
- Nothing outside `gui/` imports `gui/`. `import hrfunc` must not load NiceGUI.
- `spatial/` and `viz/` stay modality-neutral: no HbO/HbR, optode or channel logic.
- Public API: `hrfunc.__all__`. More detail: [docs/internal/architecture.md](docs/internal/architecture.md).

## Scientific rules

**Ask the owner before changing or assuming any scientific behaviour:** normalisation, filtering, thresholds, units,
statistics. These are deliberate or need a decision; don't "fix" them:

- HRFs and activity are in **arbitrary units**. The kernel is normalised to a peak of 1 and estimates stay z-scored.
- Preprocessing constants: scalp-coupling cutoff 0.95, `ppf=0.1`, detrend order 3, 0.01–0.2 Hz band.
- The preprocessing pipeline exists **twice**: `preprocess_fnirs` in `hrfunc.py` and `run_pipeline_sync` in
  `gui/components/preprocess_panel.py`. Change both or neither.
- **Never average or pool HbO with HbR.** They are roughly inverse, so they cancel.
- ROI averages pool the per-subject `estimates` of every channel, and leave out HRFs that have none; never fall back to
  `hrf_mean`. Call the count "estimates", not "subjects": one subject on three channels counts three times.
- Estimating HRFs or activity needs deconvolution-mode preprocessing. Don't preprocess twice: pass `preprocess=False`
  for data that already is.
- Bundled HRF locations are **MNE head coordinates in metres, not MNI**. Atlas lookups need the alignment affine first;
  without it they come back empty, with no error.

## API behaviour that surprises

- `preprocess_fnirs` and `estimate_activity` return a Raw, or `None` if every channel is bad. Capture and check it.
- `estimate_activity(preprocess=False)` changes its input in place. Pass a copy.
- `estimate_hrf` returns `None`; results are in `montage.channels[name].estimates`.
- `generate_distribution` adds `global_*` channels **that carry estimates**. Strip them before pooling montages.
- `montage.save` writes the montage's tree, not `channels`. A channel added only to `channels` is not saved.
- `montage.branch(**kwargs)` filters on each **channel's** context. Context passed to `montage()` or `localize_hrfs()` stays
  on the montage, so filtering on it finds nothing and warns.

## GUI

Read [docs/internal/gui_architecture.md](docs/internal/gui_architecture.md) before editing `src/hrfunc/gui/`. The rules
that have cost real bugs:

- A new per-project field on `AppState` must also be cleared in `_clear_project_data()`, or it leaks into the next project.
- Before showing, saving or reusing a result, check that it came from the selected scan.
- **Uploads go to the production server by default.** Set `HRFUNC_UPLOAD_URL` before trying the submission form.

## Packaging

- `packages` in `pyproject.toml` is an explicit list. A new subpackage that isn't added there doesn't ship.
- Data files must be keyed to a real package: `hrfs/*.json` belongs to `hrfunc`, not `hrfunc.hrfs`. That mistake shipped
  releases with an empty HRF library and no error. Test the built wheel, never the checkout:
  [docs/internal/releasing.md](docs/internal/releasing.md).

## Workflow

- Branch from an up-to-date `main`: `feat/`, `fix/`, `refactor/`, `chore/` or `docs/`. Commit subjects are `type: summary`.
  Changes reach `main` through a pull request.
- Fix root causes. If only a workaround is possible, stop and give the owner the options.
- Stay in scope: no unrelated refactors, annotations or style fixes. Breaking changes wait for 2.0.0.
- Review twice before a PR: architecture and data flow, then a lens that suits the change. For GUI or pipeline work, that
  is scientific correctness.
- Take a bug report literally, and test that exact claim first.
- Several agents may be working here. Use your own worktree, fetch before branching, and force-push only your own branch,
  with `--force-with-lease`. If files or commits change unexpectedly, stop and ask; don't recreate or revert them.
- Don't tag, publish to PyPI or merge without the owner's go-ahead.

## Which docs to trust

If a doc and the code disagree, trust the code and say so. `docs/internal/v1_2_0_changelog_summary.md` and the plans
marked "Historical" describe April 2026. The README examples and `docs/external/` are partly out of date.

## Private notes

The owner's agents share notes in `~/.agents/memory/hrfunc/`; start with its `MEMORY.md`. Say in your first reply
whether you could read it. If it is missing or your sandbox blocks it, carry on and don't search for it elsewhere.

- Notes are background and may be stale: check them against the code.
- Record a lasting fact there, not in your tool's own private memory. If every contributor needs it, propose adding it
  to this file or `docs/internal/` instead.
- Never copy a note into this repository without the owner's approval, and never write credentials there.
