# Raw experiment artifact archive

The raw artifact archive is stored outside the Git checkout on the current handoff workstation:

```text
~/Archives/tabular-deep-learning-benchmark-handoff-2026-12-31/
```

It has **not been uploaded**. The archive is `tabular-deep-learning-benchmark-raw-artifacts-2026-12-31.tar.gz` (10,419,403 bytes; approximately 9.94 MiB). Its SHA-256 is:

```text
ddf5ed3f1421393cfd29ba122a20cb5fd29a892f155df746933ad130991a1de2  tabular-deep-learning-benchmark-raw-artifacts-2026-12-31.tar.gz
```

The archive contains 7,214 files under the existing `results/` paths:

- Phase 2 individual experiment JSONs, failure records, and `summary.csv`.
- Phase 3 individual fit results and append-only attempt records.
- Separate Phase 3 pilot result files.

It excludes the OpenML cache, virtual environments, and machine-specific logs. The raw result JSONs contain the frozen Phase 2 configurations needed by Phase 3 validation and execution. Dataset/benchmark configuration and the Python lockfile remain in the Git repository.

Transfer the archive and both checksum files (`tabular-deep-learning-benchmark-raw-artifacts-2026-12-31.tar.gz.sha256` and `artifacts.sha256`) through an approved storage method. To verify and extract at the root of a matching Git checkout:

```bash
cd ~/Archives/tabular-deep-learning-benchmark-handoff-2026-12-31
sha256sum -c tabular-deep-learning-benchmark-raw-artifacts-2026-12-31.tar.gz.sha256
cd /path/to/tabular-deep-learning-benchmark
tar -xzf ~/Archives/tabular-deep-learning-benchmark-handoff-2026-12-31/tabular-deep-learning-benchmark-raw-artifacts-2026-12-31.tar.gz -C .
sha256sum -c ~/Archives/tabular-deep-learning-benchmark-handoff-2026-12-31/artifacts.sha256
```

The archive checksum verifies the compressed file. The content manifest verifies every extracted artifact against its SHA-256 digest. Keep the archive unchanged; it can be extracted again if the local result tree is damaged.
