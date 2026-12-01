# Identity database

The default SQLite database is `data/identity_gallery.db`. It stores anonymous
Global IDs, representative body embeddings, local-track associations, and
matching observations. It does not store names or person images.

On startup the gallery and next Global ID sequence are restored. To deliberately
clear it, run:

```powershell
.\.venv\Scripts\python.exe main.py --reset-identities
```

Normal startup never clears identity records.
