# GUI architecture and constraints

For anyone changing `src/hrfunc/gui/`. Checked against version 1.3.1. Rules that apply everywhere are in
[AGENTS.md](../../AGENTS.md).

## Structure

- One route, `/`, rendered by `pages/shell.py`. Tabs live in `components/*_panel.py`.
- `state.py` holds `AppState`, a process-wide singleton with an event bus (`subscribe` / `publish`).
- `workers.py` runs background work. Only one worker runs at a time (`state.busy`).
- Panels wrap their body in `@ui.refreshable` and refresh it from events.

## State

- **Per-project fields must be cleared in `_clear_project_data()`.** Both `set_manifest` and `reset` call it. A field left
  out leaks into the next project; montages once did, which averaged subjects from two datasets. Library and cluster
  view state is left out on purpose, because the library doesn't depend on the project.
- **Results belong to a scan.** `montage` and `activity_raw` are single slots that survive a scan change, and the library
  matches channels by name, not by scan. Compare the source scan's path first, as `_has_current_result` does.
- **`montage.save` writes the montage's tree, not `channels`.** Code that adds or removes channels must update both, as
  `_build_project_montage` does.
- If an estimate comes back empty, set `last_error`. Don't leave the previous result looking like a success.
- **Write caches with `RawCache.put()`**, not through `_cache[...]`, which skips the size limit.
  `activity_cache` is unbounded on purpose: bulk save reads every result back.
- Copy a cached Raw before calling anything that changes it (`estimate_activity(preprocess=False)`, `drop_channels`,
  `set_annotations`). `estimate_activity` can also remove channels from the montage.

## Scientific guards

Enforce these in the worker function as well as in the UI, so that no caller can skip them.

- Deconvolution mode always applies Beer–Lambert. HRF and activity estimation need haemoglobin data.
- GLM mode always applies baseline correction before the band-pass filter.
- Displaying and saving an ROI both use `_roi_average_oxygenations`, so neither can mix HbO with HbR. With both selected
  and no anchor, each gets its own entry.
- ROI averages keep only estimates of the most common length, and need at least two. The bundled library is loaded with
  `rich=True` here because the default drops `estimates`.
- Activity from estimated HRFs uses the group montage, which needs two or more subjects. Excluded subjects must be left
  out of the count as well as the pool.
- `trace_std` is the spread between estimates, so it is zero for a single scan. That is correct.
- **Saved files must not identify scans.** `estimate_sources` labels are `source_N`, never a path or name. `submit_payload`
  also replaces any other label in the uploaded copy, because files from 1.3.1 contain full paths.
- `events_io` reads a single column of only 0s and 1s as an impulse vector. That is intended; don't add a length threshold.

## Coordinates and ROIs

- HRtree matching (`hrtree_match.py`) compares scan channels and library HRFs directly, in MNE head coordinates in metres.
  No MNI step is needed. It matches HbO only with HbO and HbR only with HbR. A channel at the origin counts as unplaced.
- Atlas regions are in MNI millimetres, so they need the alignment. **Alignment is global, never per ROI:** two ROIs over
  the same library must agree on where MNI is.
- The Filter tab controls what is visible; the Cluster tab controls what is in the ROI.
- The box shape exists in `spatial/` but is hidden in the UI until it can be rotated.

## NiceGUI, pywebview and plotly traps

- **File dialogs:** get the dialog type from `_webview_compat.dialog_kind()`. The old pywebview constants can't be pickled,
  so the dialog silently never opens. Await the result if it is awaitable, because that varies by version. Separate
  extensions in a file filter with `;`.
- **Deferred timers:** a `ui.timer(..., once=True)` created inside a refreshable can fire after its parent is deleted, and
  crash. Attach it to a stable element outside, like `_deferred_anchor` in `hrtree_panel.py`.
- **Background tasks have no UI context.** Take `capture_client()` in the handler, then use `client_scope()` or
  `notify_if_alive()`. Guard `ui.notify` in any function that can also run without a page.
- **Progress callbacks run on a worker thread** and can't refresh the page. Panels poll with a timer.
- **Async handlers:** pass the coroutine function itself. NiceGUI 3.11.1 also awaits a coroutine returned by a lambda;
  other versions haven't been checked.
- **Markers at the same point hide each other.** HbO and HbR share locations, so give them different plotly symbols.
- **Sets have no order.** Never take "the first" item of an ROI key set.
- `numpy` is imported only for type checking in `hrtree_panel.py`. Import it inside a function that uses it at runtime.

## Testing

- GUI tests use NiceGUI's `User` fixture, set up by `tests/gui_main.py`. It calls Python handlers directly, so a passing test
  says nothing about browser behaviour.
- Call `state.reset()` first in any test that changes the shared state.
- `HRFUNC_WORKSPACE` moves the workspace folder (default `~/hrfunc_workspace`). `HRFUNC_UPLOAD_URL`, `HRFUNC_HEALTH_URL` and
  `HRFUNC_REPLICA_HEALTH_URL` replace the production endpoints.
