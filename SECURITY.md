# Security

## Report a problem privately

Use the private vulnerability report of the repository host (on GitHub: the repository's **Security** tab, then
**Report a vulnerability**). Please do not open a public issue for a security problem.

A good report says what you did, what you expected and what happened. If you can, say which check was meant to stop it.
Do not include real keys or tokens; a made-up value of the same shape is enough.

This is a small project with no support promise. We will read a report and answer when we can. There is no bounty.

## What counts

The kit is a guard against honest mistakes, not a wall. Read [docs/LIMITS.md](docs/LIMITS.md) first: it lists every way
around the checks that we know of. A report of one of those listed ways is not a new finding.

Things we want to hear about:

- A way to make a paid GPU launch without `--experimental` or without a passing check that the docs say is required.
- A way for a key or token to reach a GPU host, a result file, a log or the saved records.
- A way for a saved record or a downloaded file to run code or write outside the folders the kit uses.
- A check that says it passed when it did not run.

Things that are out of scope: the cloud provider's own service, the Jupyter page each rented machine offers, and what
happens when someone edits the kit's code or its plain files on purpose.
