# Geometric Motif Codebook on Akida AKD1500

Keyword recognition with a vector-quantized motif head running on BrainChip
Akida AKD1500 silicon.

**Paper (preprint):** Josh Panza, *A Geometric Motif Codebook on
Neuromorphic Silicon: Keyword Recognition with a Vector-Quantized Head on an
Akida AKD1500*, Zenodo, 2026.
DOI: [10.5281/zenodo.25364185](https://doi.org/10.5281/zenodo.25364185) ·
Record: https://zenodo.org/records/25364185

## Headline results (Speech Commands v0.02, official 10-word split)

- On-chip surgery model (seed s0): **89.47% headline / 88.08% balanced**,
  bit-identical simulator↔silicon, stateless, 1 sequence, 31/32 neural
  processors, 4.24 ms/clip. Host does only mel preprocessing + argmax over
  12 logits.
- Gate-margin seeds on silicon: s2 89.80/88.98, s1 89.69/89.18.
- Multi-seed surgery mean 89.99±0.74 / 87.93±0.44, pre-registered gate
  passed 3/5 (balanced fragile).
- Capacity: K=128 passed the gate 0/5 seeds; K=256 passed 5/5 in
  constrained QAT.

## Caveats first

- The readout is a **refit** (converter surgery), not untouched QuantizeML
  output. The stock converter collapses the readout (63.99/11.56) because
  per-class `act_step` scales are ignored by the final FC layer; the surgery
  scripts here diagnose and bypass that.
- Balanced accuracy is effectively 11-class: silence has 6 training clips
  and 0 test clips in the official split.
- Host does mel preprocessing + final argmax. No host neural compute, but
  it is not zero-host.
- Power was **not measured**. No energy-efficiency claim is made.
- 35-word vocabulary saturates (83.63% headline at K=512): motif capacity
  is the limit at larger vocabularies.
- Live-microphone keywords were strong (33/34 adjusted) but unknown
  rejection was weak (5/10). Voice recordings/logs are **not** included.

## Repository contents (code scope B)

- `scripts/` — surgery, evaluation, and reproduction scripts:
  - `akida_surgery_readout.py`, `akida_surgery_quantize.py`,
    `akida_surgery_apply.py`, `akida_surgery_silicon.py` — converter
    surgery: refit readout on exact simulator features, common-scale int4,
    hand-set FC weights, silicon verification.
  - `akida_verify.py` — silicon/simulator verification.
  - `akida_native_head_v3.py`, `akida_native_graft.py`,
    `akida_native_graft2.py` — native mappable motif head (256×64) and
    QAT graft.
  - `akida_qat_head_v23_k256.py` — constrained QAT, K=256 capacity result.
  - `akida_vq_head60.py` — host VQ motif head on converted features
    (90.36/89.86). Load traps: bare `state_dict`, enable `vq_on`,
    `model.eval()` mandatory or the codebook mutates.
  - `data_prep.py` — Speech Commands mel/manifest preparation.
- `models/` — `.fbz` model files + `SHA256SUMS` (see `models/README.md`).
- `CITATION.cff` — citation metadata pointing at the paper DOI.

Excluded by design: live-microphone voice recordings, session logs,
private host paths/credentials, and the full experiment sweep history.

## Reproduce (outline)

1. Dataset: Speech Commands v0.02 (Warden 2018, arXiv:1804.03209,
   CC BY 4.0), official lists; log-mel 40, n_fft 512, win 480, hop 160,
   center=false.
2. Toolchain: BrainChip MetaTF 2.19.3 (vendor-licensed, not included),
   `CNN2SNN_TARGET_AKIDA_VERSION=v1` (AKD1500 is Akida IP v1; MetaTF
   defaults to v2), 4-bit weights/activations, `hw_only=True` for silicon.
3. Train/graft the native head, run converter surgery, then verify:
   1 sequence, external memory 224,832 B, AllNps+Minimal mapping,
   silicon == simulator bit-identical, statelessness, latency ~4.2 ms/clip.

Exact intermediate checkpoints (front-end, host head) and cached simulator
features are inputs to these scripts; see the paper's reproducibility
section for the full checklist.

## License

Code: MIT (see `LICENSE`). Paper: CC BY 4.0 via the Zenodo record above.
Dataset: Speech Commands v0.02, CC BY 4.0 (Warden 2018). BrainChip
MetaTF/Akida tooling is vendor-licensed and not redistributed here.
