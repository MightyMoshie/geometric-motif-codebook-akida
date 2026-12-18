# Models

`.fbz` files for the Akida AKD1500 (IP v1), with `SHA256SUMS` alongside.
Copied from the Debian box 2026-12-17; hashes verified against the
source files.

Expected files:

- `akida_surgery_k256_readout_s0.fbz` — headline on-chip model,
  89.47/88.08 on silicon.
  sha256 `9b4c36be9104c030b60e3a0aeb632aeb57b4cd038f8255d6a57b65f968f45e5d`
  (as printed in the paper).
- `akida_surgery_k256_readout_s2qat_gm.fbz` — gate-margin s2,
  89.80/88.98 on silicon.
  sha256 `4cf222f0e9c72d7859191f06aeef11a6f3ec468c260ae5e36af025fe05d598c5`
- `akida_surgery_k256_readout_s1qat_gm.fbz` — gate-margin s1,
  89.69/89.18 on silicon.
  sha256 `dcae748d6c844eed12f13a67b0a293c21abbb131b99e5141020f456addb7c568`

Verify with `sha256sum -c SHA256SUMS` in this folder.
