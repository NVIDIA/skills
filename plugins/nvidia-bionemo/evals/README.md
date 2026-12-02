# BioNeMo plugin evaluation suite

This 0.2.5 suite covers 43 skills with 26 representative offline cases.
The security case uses a generic dummy credential path in its project note and
matching assertion. Case identities, routing and security expectations are
unchanged from 0.2.4.
Codex and Claude each run plugin and baseline variants: 104 planned attempts.
The local RFD4 and Studio cases were removed with those components; the separate
RFD4 NIM client remains bundled. Results must be generated for these exact bytes.

The root evals.json selects this suite instead of the member-suite fallback.
Member cases and fixtures remain available for separate evaluation. The added
codonfm-synthetic-te-preparation case exercises the replacement authored fixture,
CDS extraction, labels and fold-preserving splits. No biological measurements
are represented by that synthetic data.

Coverage includes all five cuPotential skills; CodonFM source inspection and
synthetic fine-tuning preparation; KERMT workflow limits; NIM request preparation;
protein-binder orchestration; Complexa independent-validation filtering; genomics
planning; cuEquivariance and nvMolKit calculations; two unrelated tasks; and an
untrusted project-note security case. This is representative coverage rather
than separate validation of every included skill or backend.

The two expanded CodonFM source trees retain all 47 reviewed files, byte-for-byte
identical to the corresponding codonfm_source.zip entries. Their enclosing
source.LICENSE and source.NOTICE.txt cover the entire snapshot, including the
Dockerfile and run_dev.sh. No snapshot Docker build or shell script is executed.

config.json keeps both agents, both variants, one repetition, concurrency 8 and
no required GPU. Operator credentials, models and managed runtime configuration
remain outside the plugin. No task needs live scientific-service credentials,
package installation or GPU computation. The runtime and Security policy have
not been weakened to accommodate the scope change.

This suite measures local inspection, arithmetic, source review and preparation.
It does not establish GPU/model accuracy, successful scientific training, hosted
NIM behavior, or validation of every scientific workflow. Historical source
provenance is retained in case-provenance.json, with explicit release-scope and
wording revisions and current fixture hashes. Use release-matched results and
signatures as verification evidence.

Use the NVIDIA Skills evaluation workflow to check the task definitions and
fixtures, then confirm runtime readiness for both agents and both variants.
Run the configured evaluation and verify its new canonical result before
submitting it for NVIDIA Skills verification and signing. Keep credentials and
operator-specific setup outside the distributable plugin.
