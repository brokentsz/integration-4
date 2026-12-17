# Secret provisioning

Real secret files are **not** in git (see `.gitignore`). Create them once:

```bash
mkdir -p secrets
openssl rand -base64 24 | tr -d '\r\n' > secrets/db_password
openssl rand -base64 48 | tr -d '\r\n' > secrets/jwt_secret_key
chmod 600 secrets/db_password secrets/jwt_secret_key
```

> `tr -d '\r\n'`: on Windows (Git Bash) `openssl` ends its output with CRLF.
> A stray `\r` becomes part of the PostgreSQL password at volume
> initialisation (the entrypoint keeps it), while the application strips it,
> and authentication fails. Strip both characters.

PowerShell (Windows) equivalent:

```powershell
New-Item -ItemType Directory -Force secrets | Out-Null
[Convert]::ToBase64String((1..24 | % { Get-Random -Max 256 })) | Set-Content -NoNewline secrets/db_password
[Convert]::ToBase64String((1..48 | % { Get-Random -Max 256 })) | Set-Content -NoNewline secrets/jwt_secret_key
```

| File | Consumed by | Container path | Purpose |
|---|---|---|---|
| `db_password` | postgres, orders-api | `/run/secrets/db_password` | PostgreSQL authentication |
| `jwt_secret_key` | orders-api | `/run/secrets/jwt_secret_key` | HS256 token signing key |

`*.example` files contain placeholders only and document the format.

**Important:** `POSTGRES_PASSWORD_FILE` is applied only when the `pgdata`
volume is initialised for the first time. Changing `db_password` later does
not change the password inside an existing database - see REPORT.md (R3.4).
