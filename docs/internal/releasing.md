# Releasing HRfunc

Nobody tags or publishes without the owner's go-ahead.

1. Bump `version` in `pyproject.toml` and add a section to `CHANGELOG.md`.
2. Run the full test suite: `python -m pytest -q`.
3. Build into an empty folder: `uv build --out-dir <dir>` (or `python -m build --outdir <dir>`).
4. **Check the artifacts, not the configuration.** Both must list `hbo_hrfs.json` and `hbr_hrfs.json`:

   ```bash
   unzip -l <dir>/*.whl | grep hrfs
   tar -tzf <dir>/*.tar.gz | grep hrfs
   ```

5. **Load the library from the wheel**, outside the checkout, in an environment that has the dependencies:

   ```bash
   mkdir /tmp/hrfunc-wheel && unzip -q <dir>/*.whl -d /tmp/hrfunc-wheel && cd /tmp/hrfunc-wheel
   PYTHONPATH=/tmp/hrfunc-wheel python -c "
   import hrfunc; print(hrfunc.__file__)
   m = hrfunc.montage()
   print(len(m.hbo_tree.gather(m.hbo_tree.root)), len(m.hbr_tree.gather(m.hbr_tree.root)))" | grep -E '__init__|^[0-9]+ [0-9]+$'
   ```

   The path must be inside `/tmp/hrfunc-wheel`. Version 1.3.2 loads 11 HbO and 11 HbR entries. Zero means the library is missing.

6. Run `twine check <dir>/*`, then tag `vX.Y.Z` and publish.

## Why steps 4 and 5 exist

The HRF library is loaded from `src/hrfunc/hrfs/`, a data folder with no `__init__.py`. It was once declared under
`hrfunc.hrfs`, which isn't a package, so setuptools matched nothing and wheels shipped with an empty library. Nothing
failed: a missing file only prints a message, and every channel falls back to the canonical HRF. A source checkout always
has the files, so neither the tests nor an editable install can show the problem. It was fixed in 1.3.1.

The same applies to any new data file, and to new subpackages, which must be added to `packages` by hand.
