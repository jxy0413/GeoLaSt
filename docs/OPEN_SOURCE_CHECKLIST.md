# Open-source Release Checklist

Before pushing to GitHub:

- [ ] Replace all `TBD` checkpoint links in `MODEL_ZOO.md`.
- [ ] Confirm generated table CSVs match the final manuscript, but do not commit them unless they are intentionally released as small metadata assets.
- [ ] Confirm SpaceNet7-RQM manifests and QMS metadata are versioned separately from raw SpaceNet 7 imagery.
- [ ] Run `python tools/smoke_test.py`.
- [ ] Run `python tools/smoke_test.py --no-torch`.
- [ ] Run a small diagnostic pair construction command with `--limit 2`.
- [ ] Confirm no local absolute paths are present.
- [ ] Confirm no datasets, checkpoints, logs, or cache folders are staged.
- [ ] Confirm third-party backbone licenses allow the documented usage.
- [ ] Confirm GitHub Releases or Zenodo assets are used for versioned metadata that is too large for git.
- [ ] Add final paper DOI, arXiv link, or Zenodo DOI to `CITATION.cff` when available.
