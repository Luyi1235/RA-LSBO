# X-57 Case B R9 ? new A1 supplement

The complete-observations-only arm ran for six seeds through N64: 336 new physical evaluations, with 48 shared initialization records reused. Other arms were not rerun. See `publication.json` for code and reference commit identities, counts and outcomes.

`results/` contains N16, N32, N48 and N64 reports, four-arm tables and compressed ledgers. `worker-artifacts/` contains the original task files and solver work, split by seed. Runtime lock files are omitted. `launcher/` contains the original logs and launcher status. The launcher did not obtain the Python exit code; successful completion was independently checked against `VERIFIED_NEW_A1 64 336`, 336 settled task receipts, and all checkpoint manifests.
