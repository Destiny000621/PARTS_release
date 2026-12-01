# Credentials and public repository hygiene

Supply API keys, model-hub tokens and tracking credentials through the provider's
environment variables or a local secret store. Keep credentials out of Python,
YAML, notebooks, shell examples, integration patches, command output and Git.
Examples should refer to variable names, never copy a live token into a command.

The `.gitignore` excludes local environment files, credential/key files, runtime
logs, replay data and per-run output directories. Ignore rules do not protect
already tracked files, and do not replace a review before publishing.

## Check before publishing

With [Gitleaks](https://github.com/gitleaks/gitleaks) installed, run from the
repository root:

```bash
git fetch origin --prune
gitleaks git . --log-opts="--all" --redact=100
```

This scans reachable Git history, including fetched branches. To scan the exact
staged tree as well, export it to a temporary directory and run `gitleaks dir`
there; this also checks files before their first commit. Do not upload scanner
reports containing credential values. CI checks repository history with redacted
output on pushes and pull requests.

If a real credential was committed, revoke or rotate it with its provider first.
Deleting its current line does not remove it from prior commits, forks, caches
or clones. Coordinate any necessary history cleanup with collaborators and
repository administrators; do not rewrite active branches without coordination.

Runtime logs and detailed experiment records belong in local run directories.
Public documentation should retain reusable commands, interface contracts and
aggregate results without embedding live credentials or machine-specific logs.
