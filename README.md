# hf_downloader

Download pinned Hugging Face files on Linux or macOS. Go 1.26 or newer
is required to build. No wget, curl or system SQLite installation is needed.

## Why not the `hf` CLI?

The official `hf download` command is a good default: it pins revisions,
resumes interrupted transfers and uses Xet chunk storage, which can be
faster on fast links and when updating files you already have. Use
hf_downloader when you need these instead:

- **Your own checksums.** Each file must match a SHA-256 you pinned in
  advance, not only what the server reports. A mismatch is refused and
  never published.
- **A download history.** Every attempt (started, resumed, completed,
  failed, mismatch, verified) is recorded with timestamps, bytes and
  hashes in an SQLite database next to the files.
- **No token on disk.** A token is read from stdin for one run and sent
  only to huggingface.co; it is never saved, logged or put in arguments.
- **One static binary.** No Python, pip or Rust extension on the target
  machine, which suits servers, VMs and containers built by provisioning
  tools.
- **Partial files are kept.** An interrupted download keeps its partial
  file and resumes later; files the tool did not create are never touched.

hf_downloader downloads through the plain `resolve` URLs, so it works
with Xet-backed repositories but does not deduplicate chunks. If you
frequently re-download updated revisions over a fast link, `hf` will
likely be faster.

## Verified downloads

```sh
hf_downloader fetch --db /models/.hf_downloader.db < spec.json
hf_downloader history --db /models/.hf_downloader.db
```

`fetch` reads one JSON object from stdin. Example shape (replace both
placeholder hashes with trusted values):

```json
{
  "artifacts": [
    {
      "model_id": "example",
      "repo": "owner/model",
      "revision": "0123456789abcdef0123456789abcdef01234567",
      "target_dir": "/models/example",
      "filename": "weights/model.gguf",
      "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "gated": false
    }
  ]
}
```

Use a nonempty array, a full 40-hex commit, a 64-hex SHA-256, an absolute
target directory and one or two relative filename components. Empty, `.`,
`..`, backslash, `.partial-` and `.download.` components or prefixes are
rejected. Unknown fields are errors. The entire spec is checked before
opening the DB. The DB parent must exist; its default is `downloads.db`
in the working directory.

For gated downloads set `gated` to true and supply the optional top-level
string `hf_token` from the orchestrator through stdin, not from a file,
command argument or shell trace. Public downloads need no token. Only gated
HTTPS requests to huggingface.co get a bearer header. Redirects use HTTPS
without passing credentials to the CDN. The stored URL is the original
`https://huggingface.co/<repo>/resolve/<revision>/<filename>`, not a signed URL.

Stdout contains one JSON object per event. Key fields: `model_id`,
`target_path`, `attempt`, `event`, `start_time`, `bytes_present`,
`bytes_transferred`, `duration_ns`, and, when available, `size`,
`actual_sha256`, `end_time`, `leftover` and `error`. Diagnostics go to stderr.

* `started` begins an attempt. `leftover` lists untouched `.download.*`
  entries in the target and destination directories.
* `verified` means the existing destination hashed correctly. A differing
  destination fails without replacement. Move it yourself before retrying.
* `resumed` means HTTP 206 with a validated range. `restarted` means the
  server returned 200 to a range request. HTTP 416 with a matching total
  proceeds to verification; otherwise the partial stays for inspection.
* `completed` follows size and SHA-256 verification, file sync, exclusive
  atomic rename and directory sync. `mismatch` removes only the bad partial.
* `failed` reports other errors. Rerun the same spec after interruption
  (including SIGINT or SIGTERM). The downloader rehashes existing bytes
  before requesting the remainder. A failure after rename can leave a
  complete destination; the next run verifies it.

Exit codes: 0 all successful, 1 artifact, lock, storage or interruption
failure, 2 invalid fetch input or command syntax. Artifacts run sequentially;
ordinary download failures do not prevent later attempts.

Use trusted, dedicated directories on a local filesystem supporting flock,
exclusive rename and directory sync. Reserve `<target_dir>/.partial-<sha256>`
for the downloader: an existing single-link regular file owned by the running
user at that exact name is treated as resumable state. Do not place unrelated
files there, edit the directory during a transfer, or alias the database and
artifact paths. Use one database per volume. `<db>.lock` excludes concurrent
writers and purge previews; the persistent lock file is harmless after exit.

## Inventory and partial cleanup

```sh
hf_downloader inventory --db /models/.hf_downloader.db
hf_downloader inventory --db /models/.hf_downloader.db --root /models --json
hf_downloader purge-partials --db /models/.hf_downloader.db --older-than 168h --model example
hf_downloader purge-partials --db /models/.hf_downloader.db --older-than 168h --model example --yes --json
```

Both commands expect an existing fetch database. Output is a table by
default or one JSON object per line with `--json`. `path` names the file
being reported; `target_path` is the intended final destination.

`inventory` opens SQLite read-only without taking the fetch lock. It lists
each artifact, then recursively scans known target directories and the
optional additional `--root` for unclaimed files. Overlapping scans do not
duplicate paths. This is a snapshot, not a checksum verification:

- `complete`: a prior `completed` or `verified` event and a regular
  destination matching the recorded size. `completed_at` is the latest
  successful check or publication. The SHA-256, revision and repo are pins.
- `partial`: a reserved `.partial-<sha256>` in the target directory,
  even for a nested filename. `bytes_present` is its current length, `size`
  the expected total when known, and `age_seconds` time since modification.
  `attempt`, `outcome` and `attempt_time` describe the last fetch event.
- `missing`: neither a confirmed destination nor a usable partial.
- `leftover`: an unclaimed file, including `.download.*`, legacy partials,
  unknown hashes and unverified destinations. Never a purge candidate.

`purge-partials` **only previews** (`would-purge`, with byte counts) unless
you supply `--yes`. Combine an exact `--model` ID with `--older-than` (Go
duration, e.g. `24h` or `30m`); omitted filters match all eligible files.
It does not scan for candidates or accept `--root`. It skips existing
destinations and protects shared partials if any owner is excluded.
Use canonical target directories without symlinks.

Purge takes the same nonblocking DB lock as fetch. Before deletion it
also locks the partial, checks that it is still the same single-link
regular file owned by the current user, and unlinks relative to the
target directory. A busy lock fails the command. Each deletion records
`purged` with the removed `bytes_present` on the existing attempt, not a
new fetch. A batch may stop after earlier deletions. As with fetch, use
trusted directories and leave reserved names exclusively to this tool.

## Provenance and old queues

The additive SQLite migration retains `downloads` and `download_runs`.
`artifacts` stores model ID, repo, revision, filename, pinned URL, target,
expected hash and known size. Identity is model ID, URL, target and hash.
`events` stores attempt numbers, progress, UTC timestamps, durations,
byte counts, sizes, actual hashes and outcomes. A crash may leave an attempt
without a terminal event. `history` emits one JSON line per artifact with
the latest event and cumulative `attempts`, including cache checks.

```sh
hf_downloader load -o /models -f models.txt
hf_downloader list
hf_downloader download --retries 3
hf_downloader list --downloaded
```

`load` also accepts URL arguments instead of `-f`. Use `--force` to reset
queue entries, not overwrite files. Supply direct public Hugging Face URLs
without credentials or query parameters except `?download=true`. Legacy
downloads use HTTP and separate `.partial-legacy-` files, refuse existing
destinations and have no trusted checksum. Use `fetch` for provisioning.

## Check and build

```sh
go test -race -shuffle=on -count=1 ./...
go vet ./...
go run honnef.co/go/tools/cmd/staticcheck@v0.8.2 ./...
mkdir -p dist
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -o dist/hf_downloader-linux-amd64 .
CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -trimpath -o dist/hf_downloader-darwin-arm64 .
(cd dist && shasum -a 256 hf_downloader-* > SHA256SUMS)
```

Tests use loopback HTTP servers and temporary SQLite files, not the Hub.
