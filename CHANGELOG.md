# Changelog

## Unreleased

### Added
- `grade_match.py`: `--report html [--out page.html]` writes a self-contained page with side-by-side luma/RGB
  histograms (reference, ours, predicted after the fix; reference as a dashed overlay), a mid frame of each,
  the metric table and the suggested Levels/saturation fix. Text output is unchanged.
- `datamosh.py`: `--preview [DIV]` fast low-res H.264 pass to `<out>_preview.mp4` (same fps and frame numbers, so
  `--bloom` values carry over to the full pass), and `--compare FILE.gif|.mp4` writes the clean cut and the mosh
  side by side. The tool now prints the cut frame and warns about `--bloom` frames that are not P-frames.

### Fixed
- `datamosh.py`: the temp folder with the intermediate streams was never deleted. Bad `--bloom` tokens now exit
  with a clear message instead of a traceback, and the same frame given twice adds up instead of the last one winning.

## v1.1.0 (2026-11-28)

### Added
- `curve_fit.py`: AE keyframe export. With `--out`, every fit also writes `prefix_keys.json` (2 keys with times,
  values, influence and speed) and `prefix_keys.jsx`, which puts those keys on the selected layers at the playhead.
  `fit --all` fits every property that moved and writes one graph and one keys file per property.
  `series --prop scale|rot|x|y` says which transform property the values belong to.
- `ramp_profile.py`: per-frame speed-ramp profiles (apex, beat, step) with CSV/JSON export. Ramps are clamped so they
  never read past the end of the source.
- `beat_map.py`: `--grid beat|8th|16th` and `--csv` marker export (HH:MM:SS:FF at `--fps`) for Premiere.
- pytest smoke tests for every Python tool, all on synthetic input (no media in the repo).

### Fixed
- `beat_map.py`: one transient counted as several hits.
- `curve_fit.py`: `--prop auto` measured the range of NaN-padded tracks (bbox mode) as if the gaps were zeros.
  An unknown `--prop` or command now exits with an error.

## v1.0.0 (2026-11-12)
First release: `datamosh.py`, `curve_fit.py`, `grade_match.py`, `beat_map.py`, `keyalpha.py`, `voice_fx.py`, Swift tools.
