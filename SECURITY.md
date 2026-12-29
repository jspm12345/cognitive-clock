# Handling restricted research data

Use a protected environment approved by the data custodians. Keep study inputs, original source files, temporary files, generated maps, model objects, predictions, linkage keys, run manifests and all derived outputs outside this repository. The working tree permits a limited set of code, documentation and aggregate specifications. An ignore rule is only a convenience and cannot prevent an explicit forced addition.

Before sharing a change, run the synthetic tests, inspect `git diff --cached` and review the complete file list and branch history. Check especially for absolute workstation paths, names or identifiers in examples, raw values, small cells, screenshots, secrets, linkage keys, diagnostic logs and unintended file formats. Use institutional procedures for incident handling. Never post participant details to a public issue tracker.

This checkout reads numeric and string arrays with Python object deserialization disabled. Only use files from trusted sources. Linkage hashes help detect accidental mismatches between inputs and derived files. They are not access controls.

The article, source datasets, atlas and dependencies have separate terms.
