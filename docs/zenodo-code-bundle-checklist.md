# Zenodo code bundle + GitHub push checklist — 2026-12-17

Paper is published: DOI 10.5281/zenodo.25364185,
https://zenodo.org/records/25364185 (clean link only; token links are
private access, never share them).

## Before anything external (Josh approval)

- [x] Josh creates the GitHub repo (suggested name:
      `geometric-motif-codebook-akida`) and confirms public visibility.
      Nothing is pushed before that.
- [x] Copy the three `.fbz` files from the Debian box into `models/`
      (see `models/README.md`); regenerate `models/SHA256SUMS`;
      confirm s0 hash matches the paper
      (`9b4c36be…f45e5d`); record full s1/s2 gate-margin hashes.
      Done 2026-12-17: s1 `dcae748d…c568`, s2 `4cf222f0…98c5`,
      verified source == copy.
- [x] Final scrub pass on the exact tree being pushed: no private
      paths, hostnames, IPs, credentials, voice wavs, or session logs.
      Local scrub 2026-12-17: clean for `/home/`, host/IP patterns,
      password/token/secret/api-key patterns in `scripts/`.
- [x] Confirm script set = scope B (surgery/eval/reproduction only,
      11 scripts) and MIT LICENSE present.

## GitHub push (after Josh creates repo + approves)

- [ ] `git init`, add README/LICENSE/CITATION.cff/.gitignore/scripts/
      models, first commit, push to Josh's repo.
- [ ] Set repo description + topics (neuromorphic, akida, keyword
      spotting, vector quantization); About link = paper DOI.
- [ ] Tag `v1.0.0` matching the paper version.

## Zenodo code bundle (separate record, cross-linked)

- [ ] Preferred: enable Zenodo–GitHub integration for the repo and
      archive the `v1.0.0` release (mints its own DOI), **or** direct
      upload a zip of the same tree.
- [ ] Metadata: title "Geometric Motif Codebook on Akida AKD1500 —
      code and models", author Panza, Josh (Researcher), license MIT,
      version 1.0.0, keywords matching the paper record.
- [ ] Related identifier: paper DOI 10.5281/zenodo.25364185,
      relation "is supplement to" (code record → paper).
- [ ] After the code DOI lands, add it back: GitHub README badge/link
      and, if editing paper metadata, a related-identifier on the
      paper record (metadata edits do not change the PDF/DOI).
- [ ] Verify both DOIs resolve from the clean public links before
      announcing either.

## Do not

- Do not include voice recordings or live-mic logs in repo or bundle.
- Do not share tokenized Zenodo links.
- Do not soften caveats (refit readout, balanced 3/5, silence 6/0,
  host mel+argmax, power unmeasured) in repo or bundle descriptions.
