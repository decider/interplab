# Revisit a study from Hugging Face

Interplab has two opt-in ways to use your own private Hugging Face dataset:

- `run SPEC --hf-sync PREFIX --keep-local` syncs finished per-unit results during a run. Drop `--keep-local` to
  free local capture space after upload verification. These uploads alone are not complete, portable study records.
- `hf_history save` archives an idle study as a named snapshot. You can list and reopen these snapshots from a
  fresh checkout with no GPU and no dependency on the original machine.

## Set up and save

Install the `store` extra (`uv pip install -e '.[store]'`), set `INTERPLAB_HF_DATASET` to your dataset ID
(`owner/name`), and provide `HF_TOKEN` locally through your environment. Use a scoped write token for saving
and a scoped read token for listing and restoring. If needed, run `python -m interplab.infra.hf_store create`
once to create the private dataset. Keep your token off the rented GPU.

Review the target dataset's access and the contents before saving. Study specs, wave inputs, results and
transcripts can themselves contain sensitive material; the snapshot does not redact them. Close the study and
finish any pending sync before archiving. Use a new name per snapshot:

```bash
python -m interplab.exp.hf_history save studies/my_study/study.json my-study-2026-12-02 --confirm-upload
python -m interplab.exp.hf_history list
python -m interplab.exp.hf_history restore my-study-2026-12-02 runs/restored/my-study
```

Restore uses a single Hub revision, checks the size and SHA-256 of every file and refuses an existing
destination. It downloads all archived captures, so allow enough local disk. Read the restored data directly:

```python
from pathlib import Path
from interplab.exp.records import Study

snapshot = Path("runs/restored/my-study")
data = Study.load(snapshot / "study", raw=snapshot / "raw")
print(len(data.done()))
```

Snapshots include the study spec, saved lock, smoke receipt, final report, analysis, cost receipts, waves,
unit outputs and capture arrays, and evaluator scores where present. Local secrets, code, raw-store settings,
operational logs and API caches are excluded. A previously evicted capture can be included if the local sync
manifest still points to it and the content matches its recorded checksum. Saving such a snapshot can require
temporary space for the evicted captures and additional Hub storage.

This is for revisiting evidence, not resuming jobs or re-running study code. It does not migrate older uploads.
To archive an older sync, use the original study files and raw store (including the sync manifest for evicted
captures). Files that were never saved, or are no longer accessible, cannot be recovered from a snapshot command.
