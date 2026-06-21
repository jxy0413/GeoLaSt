# Open-source Release Checklist

Before pushing to GitHub:

- [ ] Replace all `TBD` checkpoint links in `MODEL_ZOO.md`.
- [ ] Confirm each table CSV matches the final manuscript.
- [ ] Run `python tools/smoke_test.py`.
- [ ] Run a small diagnostic pair construction command with `--limit 2`.
- [ ] Confirm no local absolute paths are present.
- [ ] Confirm no datasets, checkpoints, logs, or cache folders are staged.
- [ ] Confirm third-party backbone licenses allow the documented usage.
- [ ] Add final paper DOI or arXiv link to `CITATION.cff` when available.
