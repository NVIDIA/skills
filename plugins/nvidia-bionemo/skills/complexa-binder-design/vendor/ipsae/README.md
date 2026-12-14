# vendor/ipsae

`scripts/validate_binders.py` computes **ipSAE** (interaction prediction Score from
Aligned Errors) using the canonical script from the Dunbrack lab. The script is
bundled verbatim as `ipsae.py`; no download or fetch step is needed.

## Attribution

- **Source:** <https://github.com/DunbrackLab/IPSAE/blob/6174cf9e71cb1bd660cc805856a18c4871a6dec3/ipsae.py>
- **Author:** Roland L. Dunbrack Jr., Fox Chase Cancer Center
- **License:** MIT (full upstream text in `LICENSE`; original script header preserved)
- **Provenance:** immutable source revision and SHA-256 digest in `VENDOR.md`
- **Reference:** Dunbrack, "Rēs ipSAE loquunt: What's wrong with AlphaFold's ipTM
  score and how to fix it," bioRxiv 2025.02.10.637595.

ipSAE runs in Boltz mode here: `ipsae.py <pae.npz> <model.cif> <pae_cutoff> <dist_cutoff>`.
