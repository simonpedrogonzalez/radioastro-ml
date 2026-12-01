# Calibrator field mismatches in extracted data

Checked 2026-11-18. Some folders under `data/extracted/<id>/` contain a different calibrator from
the source `<id>` named in the catalog (`collect/small_subset/small_selection.csv`). The name is
wrong, not the physics: each MS holds real, calibrated data for whatever field was extracted.

## Cause

The fetcher extracts the field named by the manifest's `gain_calibrator_name`. For the affected
entries that name pointed to another phase calibrator in the same observation:

- some names were inherited from historical inputs without checking them against the requested
  source's position;
- the manifest builder used a heuristic that picked the observation's most-observed phase
  calibrator, whether or not it was the requested source.

Nothing downstream detects this. Thermal simulation, v2 generation and training model whatever is at
the MS phase centre, so a mislabeled source "succeeds" under the wrong name.

Consequences:

- **Wrong identity and flux provenance.** Catalog metadata or an NRAO flux looked up for `<id>` can be
  attached to a different object.
- **Duplicate objects.** The real calibrator may already be in the dataset under its own ID, observed in
  a different execution block.
- **Split leakage.** If the two copies land in different splits, train and test are no longer
  independent.

## How it was checked

The field name and J2000 position in each extracted MS's `listobs.txt` were compared with the catalog
`ra`/`dec` of the folder's ID. Correct fields agree within 0.02 arcsec. Every mismatch is at least
5 degrees away. Names were used only to identify which object a field actually is.

## Code status

- **nrao-archive-fetcher `1fa1fb3`: fixed** (`field_match.py`, `build_manifests.py`,
  `extract_entry.py`; fetcher tests pass).
  - The manifest builder keeps an inherited name only if it matches the catalog position. Otherwise
    it resolves the phase-calibrator field at that position from the archive's scan intents, or
    rejects the entry.
  - New archive candidates must have a phase-calibrator scan within 5 arcsec of the requested
    position. The most-observed-calibrator heuristic is gone.
  - Extraction reads the field's `PHASE_DIR` from the MS and refuses to split it unless it is within
    5 arcsec of the catalog position.
- **radioastro-ml: no identity check of its own.** It trusts the folder name and relies on the
  fetcher's extraction check. Data extracted before `1fa1fb3` was never checked by the code; this
  document is that check.

## Extension sources (ext62): 8 of 62 mismatched

The other 54 match. Archive status says whether the intended source is a phase calibrator in the
same execution block (EB), which the fixed fetcher requires.

| ID | Extracted field (wrong) | Separation | Real object already in dataset as | Intended field in the same EB | Action |
|---|---|---|---|---|---|
| 0437-187 | J0149+0555 | 48.1 deg | 0149+059 (train) | J0437-1844, phase cal | re-extracted |
| 1753+288 | J1740+5211 | 23.5 deg | 1740+521 (ext62) | J1753+2848, phase cal | re-extracted |
| 1833-210 | J1820-2528 | 5.3 deg | none | J1833-2103, phase cal | re-extracted |
| 2035+189 | J2049+1003 | 9.5 deg | none | J2035+1857, phase cal | re-extracted |
| 2206-185 | J1923-2104 | 38.2 deg | 1923-210 (train) | J2206-1835, phase cal | re-extracted |
| 1051+213 | J1125+2610 | 9.2 deg | 1125+261 (train) | J1051+2119 present, **not** a phase cal | dropped |
| 1407+284 | J1125+2610 | 35.7 deg | 1125+261 (train) | J1407+2827 present, **not** a phase cal | dropped |
| 0713+438 | J0958+3224 | 33.9 deg | none | J0713+4349 present, **not** a phase cal; that object is already train `0449+113` (see below) | dropped |

- 1051+213 and 1407+284 come from the same EB (18B-316 eb37535740), which was downloaded twice.
- The dropped sources would need a different observation, meaning a new archive search and download.
- The earlier thermal run `extracted_thermal_simulation_comparison_ext62_20261117` (job 2506636) used
  the wrong data for these 8. Three of its 20 "successes" (1051+213, 1407+284, 2206-185) were mislabeled.

### Re-extraction (done 2026-11-18)

- **Job.** Granite job 2519310, 54 s, all 5 exit 0. It ran fetcher `extract_entry.py` at `1fa1fb3`
  through `bin/run casa`, from the retained downloads, so nothing was re-downloaded. Scripts, corrected
  entry JSONs and logs are in `$RADIOASTRO_SCRATCH/ops/ext62-reextract-20261118/`.
- **Installed.** Each corrected MS and its sidecars are at `data/extracted/<id>/<id>/`, with sidecar
  paths rewritten.
- **Set aside, not deleted.** All 8 wrong extractions were moved to
  `$RADIOASTRO_SCRATCH/data/extracted_misidentified_20261118/<id>/`.
- **Fetcher manifest** (`data/nrao-archive-fetcher/runs/small_remaining/manifest.json`; backup
  `ops/ext62-reextract-20261118/manifest.before.json`):
  - The 5 fixed entries have the correct `gain_calibrator_name`, plus `replaced_gain_calibrator_name`
    and `field_check: archive_position_match`.
  - The 3 dropped entries are `request_status: extraction_error` (final; the fetcher will not
    re-download them), with the reason in `last_error`.
- **Corrected ID list.** `data/nrao-archive-fetcher/ext62_corrected_source_ids.txt` lists the 59
  remaining sources. The original 62-ID list is kept. The position check passes for all 59.
- **Downloads.** Keep the 8 raw downloads until the replacement thermal run has succeeded.

| ID | Field | SPW start | Rows | On-source | NRAO flux sidecar |
|---|---|---|---|---|---|
| 0437-187 | J0437-1844 | 7.976 GHz | 13325 | 438 s | available |
| 1753+288 | J1753+2848 | 1.988 GHz | 31200 | 508 s | available |
| 1833-210 | J1833-2103 | 1.000 GHz | 15275 | 760 s | available |
| 2035+189 | J2035+1857 | 1.988 GHz | 16575 | 366 s | ambiguous (2 models cover the SPW), so CLEAN fallback |
| 2206-185 | J2206-1835 | 1.008 GHz | 17700 | 295 s | available |

Flagging was not inspected. The replacement thermal run uses `--simulation-flags unflag`.

## Existing v2 sources: 9 mismatched (not changed)

Frozen v2 is left as is. All 9 are in train or test, and none of the duplicates crosses splits, so
there is no train/test leakage. v2 measured flux from the extracted data itself, so the physics is
consistent. The labels are wrong, and 7 train objects appear twice.

| ID | Split | Extracted field (actual object) | Separation | Same object also in dataset as |
|---|---|---|---|---|
| 0242-215 | train | J0609-1542 | 49.2 deg | 0609-157 (train) |
| 0416-209 | train | J0240-2309 | 22.3 deg | 0240-231 (train) |
| 0449+113 | train | J0713+4349 | 45.0 deg | 0713+438 (ext62 ID, dropped) |
| 0650-166 | train | J0653-0625 | 10.2 deg | 0653-064 (train) |
| 1305-105 | train | J1246-0730 | 5.7 deg | 1246-075 (train) |
| 1352-442 | train | J1432-1801 | 27.5 deg | 1432-180 (train) |
| 1411+522 | train | J1119-0302 | 66.1 deg | 1119-030 (train) |
| 1439-169 | train | J1150-0023 | 44.7 deg | none |
| 1520+202 | test | J1206+6413 | 54.4 deg | none |

Remember these when combining old and new parts (runbook Step 6) and when reading per-source
results. `scripts.dataset_v21 build` does not detect duplicates.

## Checked 2026-11-30 from the MS: the 12 existing sources without `listobs.txt`

`scripts/source_identity.py` (FIELD `PHASE_DIR` vs catalog position, 5 arcsec; job 2643431) was run on
all 202 partition IDs. It reproduces the 9 mismatches above and finds one more among the 12 sources that
had no `listobs.txt`; the other 11 match.

| ID | Split | Extracted field (actual object) | Separation | Same object also in dataset as |
|---|---|---|---|---|
| 0616-349 | train | J0447-2203 | 23.3 deg | none |

- **Origin.** One of the 12 `extracted3` sources (added to the partitions in `3728e61`, 2026-09-28). They
  were extracted locally with `scripts/extraction_pipeline.py` (from `collect/small_subset/small_selection.csv`),
  not by nrao-archive-fetcher. 0616-349 is listed as a candidate in the fetcher's `repeated_up_to_3`
  manifest, but that group was never requested or downloaded. The fetcher fix (`1fa1fb3`) does not apply here.
- **Duplicates.** J0447-2203 (`0447-220`) is not in the dataset under any other ID, including ext62 and
  small28, so there is no duplicate and no split leakage.
- **Where it is used.** v2 train: 85 of 8500 rows in `runs/dataset-v2-matched-train` (1%). Every train set
  built on top of v2 train inherits those rows: v2.1, v2.2, v2.3, `dataset-v2-220-train` and
  `dataset-v2-220-oldval-train`. It is not in any val or test set. All models trained so far have seen it.
- **Impact.** The label is wrong (the data is J0447-2203). As with the other 9, v2 measured flux from the
  extracted data, so the simulation is self-consistent. Per-source metadata looked up by the name
  0616-349 (catalog band/flux) refers to a different object.

Like the other 9, it is left unchanged in frozen v2. `scripts/run_thermal_extension.py` now runs this
check on every requested ID and refuses to simulate if any fails.

`data/extracted/` also contains two stray non-source files, `322.html` and `tanmoy_has_seen.txt`. They
were ignored.

## Related extraction problem: a fully flagged SPW was selected (ext62, 11 sources)

Found 2026-11-18 while upgrading flux sidecars to schema 2 (`flux_weblog recheck` against the retained
pipeline logs; backups and log in `$RADIOASTRO_SCRATCH/ops/ext62-flux-recheck-20261118/`).

The 11 sources that failed the 2026-11-17 thermal run with "DATA contains no unflagged samples" all came
back from the recheck as `unavailable: no setjy call covers the selected SPW`. They are 0119+321,
0541-056, 0958+655, 1258-223, 1409-269, 1436+636, 1445+099, 2101-295, 2134-018, 2148+069 and 2346+095.

- **Cause.** The fetcher's `select_spw` (`extract_entry.py`, unchanged in `1fa1fb3`) picks the widest
  band-matching SPW and ignores flags. Its docstring says "Flags are ignored". It usually picks SPW 0
  (SPW 32 for 1436+636).
- **What the pipeline did.** It had flagged that SPW entirely and did not apply a flux model to it.
  For example, 1258-223's setjy covers SPWs 2–17, not 0.
- **Consequence.** These extractions hold no usable visibilities and no NRAO flux. The CLEAN fallback
  cannot work either, so `--simulation-flags unflag` would only simulate on a dead SPW's geometry.
- **Fix (nrao-archive-fetcher, uncommitted on 2026-11-18).** `select_spw` now does the following:
  - It considers only SPWs with rows for the field and at least 10 MHz of bandwidth.
  - It ranks them by whether the pipeline flux model covers the SPW, then by `band_guess` match, then by
    bandwidth.
  - It takes the first one with any unflagged sample, reading FLAG in chunks and stopping early. If
    every candidate is fully flagged it raises.
  - It records every candidate it tried as `spw_selection` in `extraction_metadata.json`.
  - Pipeline logs are now parsed once (`flux_weblog.load_flux_models`). New tests cover this, and all
    66 fetcher tests pass.

### Re-extraction (done 2026-11-18)

- **Job.** Granite job 2522684, 93 s, all 11 exit 0. Scripts, entry JSONs and the fetcher diff used
  are in `$RADIOASTRO_SCRATCH/ops/ext62-reextract-spw-20261118/`.
- **Old extractions moved aside, not deleted:** `$RADIOASTRO_SCRATCH/data/extracted_flagged_spw_20261118/`.
- **Manifest updated.** Each entry's `selected_spw` now holds the new SPW and `previous_selected_spw`
  keeps the old one. Backup: `manifest.before.json` in the ops folder.
- **Position check.** Still passes for all 59 sources.

| ID | `band_guess` | Old SPW | New SPW | Centre / width | NRAO flux |
|---|---|---|---|---|---|
| 0119+321 | L | 0 (1.04 GHz) | 16 | 2.051 GHz (S) / 126 MHz | available |
| 0541-056 | C | 0 (8.40 GHz) | 2 | 8.039 GHz (X) / 126 MHz | available |
| 0958+655 | X | 0 (8.40 GHz) | 3 | **36.130 GHz (Ka)** / 128 MHz | available |
| 1258-223 | C | 0 (4.90 GHz) | 2 | 2.151 GHz (S) / 126 MHz | ambiguous, so CLEAN fallback |
| 1409-269 | X | 0 (8.40 GHz) | 2 | 4.039 GHz (C) / 126 MHz | available |
| 1436+636 | X | 32 (8.40 GHz) | 0 | 4.551 GHz (C) / 126 MHz | available |
| 1445+099 | L | 0 (1.23 GHz) | 1 | 1.357 GHz (L) / 126 MHz | available |
| 2101-295 | X | 0 (8.05 GHz) | 16 | 1.040 GHz (L) / 63 MHz | available |
| 2134-018 | L | 0 (1.42 GHz) | 2 | 1.528 GHz (L) / 32 MHz | available |
| 2148+069 | L | 0 (1.25 GHz) | 1 | 1.378 GHz (L) / 126 MHz | available |
| 2346+095 | X | 0 (8.40 GHz) | 2 | **35.505 GHz (Ka)** / 126 MHz | available |

**Band changes.** In 8 of the 11 the requested band had no usable SPW, so the chosen SPW is in another
band. Existing v2 SPWs span L–X: 63 L, 33 S, 32 C, 16 X and 1 Ku. The band is derived from frequency
everywhere downstream. 0958+655 and 2346+095 are at about 36 GHz, outside the v2 range. The noise model
supports Ka (fiducial SEFD 600 Jy), but these two are out of distribution. **Decision (user,
2026-11-18): drop both from the extension.** Their extractions stay installed but are not in
`ext62_corrected_source_ids.txt`, which now lists 57 sources. The 59-source version is kept as
`ext62_corrected_source_ids.txt.59.bak`.

Flux status for all 59 after re-extraction:

| Status | Count | Route |
|---|---|---|
| available | 45 | NRAO flux |
| ambiguous | 11 | CLEAN fallback |
| unavailable | 3 | CLEAN fallback (0431+206, 1526-138, 1538+003) |
