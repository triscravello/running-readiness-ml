"""Positive-allowlist staging of Level 8 container build contexts. Standard library only.

    python3 -I -B packaging/level8_stage.py --profile A|B|C|D \\
        --repository-root DIR --wheelhouse-root DIR --destination-root NEW_DIR

Each profile is a fixed list of (source root, source, destination, pin). Nothing is discovered,
globbed or copied recursively, ``.dockerignore`` plays no part, and no Docker or network operation
exists here. Profile D stages real artifacts for the real verifier; the code existing does not
authorize running it.

Order of work: the whole plan is validated from strings alone; the three roots are checked; every
source is opened without following links, read once within its bound and compared with its pins;
only then is NEW_DIR created. The bytes that were hashed are the bytes that are written. Sources
are re-checked afterwards and the finished output is compared with the plan.

Output: ``NEW_DIR/context/`` is the build context. ``NEW_DIR/STAGING-COMPLETE.json`` (outside the
context) appears, by atomic rename, only after every check has passed. WITHOUT THAT FILE THE
OUTPUT IS NOT A VALID CONTEXT. A failed run is never deleted automatically and its directory is
never reused.

Pins: files already in the approved commit are pinned by Git blob identity; artifacts, manifests
and wheels by SHA-256. Packaging files that are new in L8-4B are pinned by SHA-256 below. None of
them contains this tool's hash, so there is no circular dependency; this tool's own hash is
recorded outside the repository, in the L8-4B report, and checked by the operator.

Limits: no protection is claimed against concurrent arbitrary changes to the filesystem or a
privileged adversary. A file swapped between the check and the open can be opened before the
identity comparison rejects it. Pins show that bytes equal approved bytes, not that approved bytes
are harmless. Inherited image layers are outside this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from dataclasses import dataclass

REPO = "repository"
WHEELS = "wheelhouse"
CONTEXT_NAME = "context"
RECORD_NAME = "STAGING-COMPLETE.json"
RECORD_SCHEMA = "level8-staging/1"

SOURCE_LIMIT = 256 * 1024
ARTIFACT_LIMIT = 64 * 1024
WHEEL_LIMIT = 20 * 1024 * 1024
TOTAL_LIMIT = 64 * 1024 * 1024
EXPECTED_COUNTS = {"A": 24, "B": 4, "C": 6, "D": 8}

_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_BLOB = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class Entry:
    root: str
    source: str
    destination: str
    limit: int
    blob: str | None = None
    sha256: str | None = None


class StagingError(Exception):
    """``reason`` is a fixed code; ``path`` is a plan path (never file content)."""

    def __init__(self, reason: str, path: str = ""):
        super().__init__(reason if not path else reason + ": " + path)
        self.reason = reason
        self.path = path


# --------------------------------------------------------------------------- the profiles
def _existing(source: str, destination: str, blob: str, limit: int = SOURCE_LIMIT,
              sha256: str | None = None) -> Entry:
    return Entry(REPO, source, destination, limit, blob=blob, sha256=sha256)


def _pinned(source: str, destination: str, sha256: str, limit: int = SOURCE_LIMIT) -> Entry:
    return Entry(REPO, source, destination, limit, sha256=sha256)


def _wheel(folder: str, destination_folder: str, name: str, sha256: str) -> Entry:
    return Entry(WHEELS, folder + "/" + name, destination_folder + "/" + name, WHEEL_LIMIT, sha256=sha256)


# New in L8-4B (not in the approved commit).
DOCKERFILE_RUNTIME_SHA256 = "471b06f0492257b543c8f834a200a893a0f2c879ba4adc3239b742161192ee69"
DOCKERFILE_VERIFY_SHA256 = "14fc552282da7d39572ad288ecdb539cf449bec347610f448a30adc684a36754"
LINUX_TEST_SHA256 = "d89fe76c4f2601e6cad71a0da11e8ab978d82e09f5583464b8fc9445cb4e8524"
LEVEL8_MANIFEST_SHA256 = "a007e449a7728f632d63ba3709109997db88e0bfe52e35b7f4263d1fc4d2b12a"
TEST_LOCK_SHA256 = "1dd064f34711236d5ba2d874501c7880ace384d63981d4ff48fcb89af198a3fc"

# The three historical serving artifacts.
ARTIFACTS = (
    ("artifacts/v4/level6_preprocessor.json", "d59626ec299ed8389a43b41ba2d0a70b55d66652aede7792bf99d8e219a9caa9"),
    ("artifacts/v4/level6_selected_model.pt", "ad5d50467e39e809aa49f1a6778f270072e6ca09e8ea3baa22b28cd0c5bb9bfb"),
    ("artifacts/v4/level7_deploy_handoff.json", "e498bf697174c58e2c8fc341622c5f4deafc58fd4c8111b0adac6194be66a952"),
)

# Git blob identities at the approved commit 3b87208fbbe0f60bf76f0ce7510aa8421efa9650.
RUNTIME_MODULES = (
    ("level7_runtime.py", "5dde93a245b4d8049b52aa01db8c5685844f43f4"),
    ("level7_service.py", "b891ca52719b52138ea4b8ac6a9b5841547c9624"),
    ("level8_explain.py", "17919c4da59db1878eae565c1c977a98dc4ad99b"),
    ("level8_worker.py", "3149ac8d00c5bd52b59ae4441feb2c8f38a0d66b"),
    ("level8_dispatch.py", "43bc2a109742f9bef89b85e105b2ac8b74488d9b"),
    ("level8_schemas.py", "290e2a6456f265a881ba4e072d428d1c0a393084"),
    ("level8_service.py", "b988a682362176f388f17d185264c598d891fe6b"),
    ("level8_compare.py", "88a91e963b4e557c1cfa561fb8d4aa22ff68711c"),
)

RUNTIME_WHEELS = (
    ("captum-0.9.0-py3-none-any.whl",
     "cda38e1d42c37591d71560bb2f5813ac4cae8d8543afac45279c7efd5945997e"),
    ("contourpy-1.4.0-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
     "018227e134b73090b06f911e773a526c77c9af426be29065500ce096a5accd4c"),
    ("cycler-0.12.1-py3-none-any.whl",
     "85cef7cff222d8644161529808465972e51340599459b8ac3ccbac5a854e0d30"),
    ("fonttools-4.68.0-cp315-cp315-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
     "b65c2f3c4449383429507a7e1b372bd759f60a2df8ddc8d6c1cf9010585576b1"),
    ("kiwisolver-1.5.1-cp315-cp315-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
     "ca7f6fe0f37ca978a1e5eb7a3a68e6413f417e78e838324947ffd420202b198b"),
    ("matplotlib-3.11.2-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
     "cc82dde2a0d3e3ad472edce04897ad7146b8d8bfd1df8a32992eebb81af18fdc"),
    ("packaging-26.3-py3-none-any.whl",
     "d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c"),
    ("pillow-13.0.0-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
     "8f36aa77f74b14a2103622b196402c71330e4e7cf4122ee45c854e9a01e0eecf"),
    ("pyparsing-3.3.3-py3-none-any.whl",
     "ece8c00a69cf01b45d0b1dedabb469c90d8caf996d4fda40f147627a122849a4"),
    ("tqdm-4.70.1-py3-none-any.whl",
     "c293e525e6fef9c20e8728fd4612df02a0aa31bb5fe91ecd93e123b1b7bffa73"),
)

TEST_WHEELS = (
    ("certifi-2026.11.20-py3-none-any.whl",
     "7422df25243767b9877031a2248cb14d09ddac9beee846f4cef3d5c9191d488f"),
    ("httpcore-1.0.9-py3-none-any.whl",
     "2d400746a40668fc9dec9810239072b40b4484b640a8c38fd654a024c7a1bf55"),
    ("httpx-0.28.1-py3-none-any.whl",
     "d909fcccc110f8c7faf814ca82a9a4d816bc5a6dbfea25d6591d6985b8ba59ad"),
)

_VERIFIER_BLOB = "ad896703fa6566a119cf47d15bd3ea5254db2d27"

PROFILES = {
    # Runtime build context.
    "A": (
        _pinned("Dockerfile.level8", "Dockerfile.level8", DOCKERFILE_RUNTIME_SHA256),
        _existing("requirements-level8.lock", "requirements-level8.lock",
                  "ad82525760fa71265e4b31e0ecd622013676f4ce"),
        *(_existing("src/" + n, "app/" + n, blob) for n, blob in RUNTIME_MODULES),
        *(_pinned(p, "app/" + p, digest, ARTIFACT_LIMIT) for p, digest in ARTIFACTS),
        _pinned("packaging/level8/serving-manifest.json", "app/serving-manifest.json",
                LEVEL8_MANIFEST_SHA256, ARTIFACT_LIMIT),
        *(_wheel("runtime", "wheelhouse", n, digest) for n, digest in RUNTIME_WHEELS),
    ),
    # Synthetic Linux verifier context.
    "B": (
        _pinned("Dockerfile.level8-verify", "Dockerfile.level8-verify", DOCKERFILE_VERIFY_SHA256),
        _existing("tests/frozen_isolated.py", "tests/frozen_isolated.py", _VERIFIER_BLOB),
        _existing("tests/test_frozen_isolated.py", "tests/test_frozen_isolated.py",
                  "b6b41d7125bfd8e2ee0515b2df750175ac2045a7"),
        _pinned("tests/test_frozen_isolated_linux.py", "tests/test_frozen_isolated_linux.py",
                LINUX_TEST_SHA256),
    ),
    # C6 test overlay context.
    "C": (
        _pinned("Dockerfile.level8-verify", "Dockerfile.level8-verify", DOCKERFILE_VERIFY_SHA256),
        _existing("tests/test_level8_image.py", "tests/test_level8_image.py",
                  "848356554b4e8f9e0eba3b75d60ff51dbd411ff7"),
        _pinned("requirements-level8-test.lock", "requirements-level8-test.lock", TEST_LOCK_SHA256),
        *(_wheel("test", "wheelhouse-test", n, digest) for n, digest in TEST_WHEELS),
    ),
    # Real four-artifact verifier context. The ORIGINAL root manifest, never the Level 8 one.
    "D": (
        _pinned("Dockerfile.level8-verify", "Dockerfile.level8-verify", DOCKERFILE_VERIFY_SHA256),
        _existing("tests/frozen_isolated.py", "verifier/frozen_isolated.py", _VERIFIER_BLOB),
        _pinned("serving-manifest.json", "staging/serving-manifest.json",
                "67f3bbb3cd892621fcab07e80cd401b3c732c6a5e3e4270badb54c00c3d139ca", ARTIFACT_LIMIT),
        *(_pinned(p, "staging/" + p, digest, ARTIFACT_LIMIT) for p, digest in ARTIFACTS),
        _existing("frozen-hashes.json", "staging/frozen-hashes.json",
                  "d8672211dfade32830f43d5b0d55b5785df64e72",
                  sha256="7576dc779e8fa5bd4e8f76e06697f9f2c546129f4a16c4b69043bf7bde7c67d4"),
        _existing("verification/level8/frozen_classification.json", "staging/frozen_classification.json",
                  "4d217fdfc3e55e1d1f659cf555d35d7132d49c73",
                  sha256="0bbab2fd21674ca281827dd8986649f27845009994fe2d261da43ef7188a4a9f"),
    ),
}

# The only (root, source, destination) triples any plan may contain, per profile.
_AUTHORIZED = {name: frozenset((e.root, e.source, e.destination) for e in entries)
               for name, entries in PROFILES.items()}


def _checkpoint(stage_name: str, path: str) -> None:
    """Deterministic test seam; does nothing in normal use."""


# ------------------------------------------------------------------- plan (strings only)
def is_canonical(path: object) -> bool:
    if not isinstance(path, str) or not path:
        return False
    return all(len(part) <= 255 and _COMPONENT.fullmatch(part) is not None and not part.endswith(".")
               for part in path.split("/"))


def _check_collisions(entries: tuple) -> None:
    """No two destinations may be equal, differ only by case, or need a file to be a directory."""
    files: set = set()
    folders: dict = {}
    for entry in entries:
        folded = entry.destination.casefold()
        if folded in files:
            raise StagingError("destination_collision", entry.destination)
        files.add(folded)
        parts = entry.destination.split("/")
        for index in range(1, len(parts)):
            spelled = "/".join(parts[:index])
            if folders.setdefault(spelled.casefold(), spelled) != spelled:
                raise StagingError("destination_collision", entry.destination)
    if files & set(folders):
        raise StagingError("destination_collision")


def validate_plan(profile: object, entries: object) -> None:
    if profile not in EXPECTED_COUNTS:
        raise StagingError("unknown_profile")
    if not isinstance(entries, tuple) or len(entries) != EXPECTED_COUNTS[profile]:
        raise StagingError("unexpected_entry_count")
    for entry in entries:
        if not isinstance(entry, Entry) or entry.root not in (REPO, WHEELS):
            raise StagingError("malformed_entry")
        if not is_canonical(entry.source):
            raise StagingError("noncanonical_source")
        if not is_canonical(entry.destination):
            raise StagingError("unsafe_destination")
    _check_collisions(entries)
    triples = [(e.root, e.source, e.destination) for e in entries]
    for triple in triples:
        if triple not in _AUTHORIZED[profile]:
            raise StagingError("unauthorized_path", triple[1])
    if set(triples) != _AUTHORIZED[profile]:
        raise StagingError("incomplete_plan")
    for entry in entries:
        if type(entry.limit) is not int or not 0 < entry.limit <= WHEEL_LIMIT:
            raise StagingError("malformed_limit", entry.source)
        if entry.blob is None and entry.sha256 is None:
            raise StagingError("missing_pin", entry.source)
        if entry.blob is not None and not _BLOB.fullmatch(entry.blob):
            raise StagingError("malformed_pin", entry.source)
        if entry.sha256 is not None and not _SHA256.fullmatch(entry.sha256):
            raise StagingError("malformed_pin", entry.source)


# ------------------------------------------------------------------- filesystem primitives
def _require_protections() -> None:
    supported = (os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
                 and os.mkdir in os.supports_dir_fd and os.rename in os.supports_dir_fd
                 and os.stat in os.supports_follow_symlinks and os.listdir in os.supports_fd
                 and all(hasattr(os, f) for f in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK", "O_CLOEXEC")))
    if not supported:
        raise StagingError("filesystem_protection_unavailable")


def _directory_flags() -> int:
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _identity(status: os.stat_result) -> tuple:
    return status.st_dev, status.st_ino


def _signature(status: os.stat_result) -> tuple:
    return (status.st_dev, status.st_ino, status.st_mode, status.st_nlink, status.st_size,
            status.st_mtime_ns, status.st_ctime_ns)


def _exact_entry(parent: int, name: str, path: str) -> os.stat_result:
    """lstat of an entry whose name appears with exactly this case and no case-folded sibling."""
    folded = [n for n in os.listdir(parent) if n.casefold() == name.casefold()]
    if not folded:
        raise StagingError("missing_source", path)
    if folded != [name]:
        raise StagingError("wrong_case", path)
    return os.stat(name, dir_fd=parent, follow_symlinks=False)


def _enter(parent: int, name: str, path: str) -> int:
    """Descriptor of the real subdirectory ``name``; links and non-directories are rejected."""
    before = _exact_entry(parent, name, path)
    if stat.S_ISLNK(before.st_mode):
        raise StagingError("symlink", path)
    if not stat.S_ISDIR(before.st_mode):
        raise StagingError("not_a_directory", path)
    child = os.open(name, _directory_flags(), dir_fd=parent)
    if _identity(os.fstat(child)) != _identity(before):
        os.close(child)
        raise StagingError("source_identity_changed", path)
    return child


def _open_directory(path: str) -> tuple:
    """(descriptor, identities from / to the directory), walking without following any link."""
    current = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    chain = [_identity(os.fstat(current))]
    try:
        for name in [p for p in path.split("/") if p]:
            following = _enter(current, name, path)
            os.close(current)
            current = following
            chain.append(_identity(os.fstat(current)))
    except BaseException:
        os.close(current)
        raise
    return current, chain


def _check_root_spelling(path: object, label: str) -> str:
    if not isinstance(path, str) or not os.path.isabs(path) or os.path.normpath(path) != path:
        raise StagingError("unsafe_root", label)
    if path == os.sep or path == os.path.realpath(os.path.expanduser("~")):
        raise StagingError("unsafe_root", label)
    if os.path.realpath(path) != path:
        raise StagingError("unsafe_root", label)
    return path


# ------------------------------------------------------------------- sources
def _check_link_count(status: os.stat_result, path: str) -> None:
    if status.st_nlink != 1:
        raise StagingError("hard_linked", path)


def _check_source_status(status: os.stat_result, limit: int, path: str) -> None:
    if stat.S_ISLNK(status.st_mode):
        raise StagingError("symlink", path)
    if not stat.S_ISREG(status.st_mode):
        raise StagingError("not_a_regular_file", path)
    _check_link_count(status, path)
    if status.st_size > limit:
        raise StagingError("oversized", path)


def _source_parent(root_fd: int, source: str) -> int:
    current = os.dup(root_fd)
    try:
        for name in source.split("/")[:-1]:
            following = _enter(current, name, source)
            os.close(current)
            current = following
    except BaseException:
        os.close(current)
        raise
    return current


def _read_source(root_fd: int, entry: Entry) -> tuple:
    """(bytes, signature) of one regular single-link file, read once within its bound."""
    parent = _source_parent(root_fd, entry.source)
    descriptor = None
    try:
        name = entry.source.split("/")[-1]
        before = _exact_entry(parent, name, entry.source)
        _check_source_status(before, entry.limit, entry.source)  # before opening anything
        _checkpoint("after_lstat", entry.source)
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)
        if _signature(os.fstat(descriptor)) != _signature(before):
            raise StagingError("source_identity_changed", entry.source)
        chunks, total = [], 0
        while total <= before.st_size:
            chunk = os.read(descriptor, min(1 << 16, before.st_size + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        _checkpoint("after_read", entry.source)
        after = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if (total != before.st_size or _signature(os.fstat(descriptor)) != _signature(before)
                or _signature(after) != _signature(before)):
            raise StagingError("source_identity_changed", entry.source)
        return b"".join(chunks), _signature(before)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent)


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def _check_pins(entry: Entry, data: bytes) -> None:
    if entry.blob is not None and _git_blob(data) != entry.blob:
        raise StagingError("git_blob_mismatch", entry.source)
    if entry.sha256 is not None and hashlib.sha256(data).hexdigest() != entry.sha256:
        raise StagingError("sha256_mismatch", entry.source)


def _reconfirm_source(root_fd: int, entry: Entry, signature: tuple) -> None:
    parent = _source_parent(root_fd, entry.source)
    try:
        if _signature(_exact_entry(parent, entry.source.split("/")[-1], entry.source)) != signature:
            raise StagingError("source_identity_changed", entry.source)
    finally:
        os.close(parent)


# ------------------------------------------------------------------- output
def _parent_directories(destinations) -> set:
    return {"/".join(d.split("/")[:i]) for d in destinations for i in range(1, d.count("/") + 1)}


def _write_new(parent: int, name: str, data: bytes) -> None:
    descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                         0o600, dir_fd=parent)
    try:
        os.fchmod(descriptor, 0o600)
        view = memoryview(data)
        while len(view):
            view = view[os.write(descriptor, view):]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_context(context_fd: int, planned: list) -> None:
    created: set = set()
    for entry, data, _ in planned:
        parts = entry.destination.split("/")
        current = os.dup(context_fd)
        try:
            for index, name in enumerate(parts[:-1]):
                spelled = "/".join(parts[: index + 1])
                if spelled not in created:
                    os.mkdir(name, 0o700, dir_fd=current)  # fails if something is already there
                    created.add(spelled)
                following = os.open(name, _directory_flags(), dir_fd=current)
                os.close(current)
                current = following
                os.fchmod(current, 0o700)
            _write_new(current, parts[-1], data)
        finally:
            os.close(current)
        _checkpoint("after_write", entry.destination)


def _validate_output(context_fd: int, expected: dict, source_identities: set) -> None:
    """The context holds exactly the planned files and the directories they need, nothing else.
    ``expected`` maps destination -> (sha256, size)."""
    wanted_directories = _parent_directories(expected)
    files, directories = set(), set()

    def walk(descriptor: int, prefix: str) -> None:
        for name in os.listdir(descriptor):
            path = prefix + name
            status = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
            if stat.S_ISDIR(status.st_mode):
                if path not in wanted_directories:
                    raise StagingError("unexpected_directory", path)
                if stat.S_IMODE(status.st_mode) != 0o700:
                    raise StagingError("unexpected_permissions", path)
                directories.add(path)
                child = os.open(name, _directory_flags(), dir_fd=descriptor)
                try:
                    walk(child, path + "/")
                finally:
                    os.close(child)
                continue
            if path not in expected:
                raise StagingError("unexpected_file", path)
            if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
                raise StagingError("unsafe_output_file", path)
            if stat.S_IMODE(status.st_mode) != 0o600:
                raise StagingError("unexpected_permissions", path)
            if _identity(status) in source_identities:
                raise StagingError("destination_not_independent", path)
            digest, size = expected[path]
            handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=descriptor)
            try:
                hasher, total = hashlib.sha256(), 0
                while total <= size:
                    chunk = os.read(handle, 1 << 16)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    total += len(chunk)
            finally:
                os.close(handle)
            if total != size or hasher.hexdigest() != digest:
                raise StagingError("output_content_mismatch", path)
            files.add(path)

    walk(context_fd, "")
    if files != set(expected) or directories != wanted_directories:
        raise StagingError("incomplete_output")


# ------------------------------------------------------------------- the staging run
def stage(profile: str, entries: tuple, repository_root: str, wheelhouse_root: str,
          destination_root: str) -> dict:
    """Stage one profile. Returns the completion record, or raises StagingError."""
    _require_protections()
    validate_plan(profile, entries)  # nothing on disk has been touched yet
    _check_root_spelling(repository_root, "repository_root")
    _check_root_spelling(wheelhouse_root, "wheelhouse_root")
    _check_root_spelling(destination_root, "destination_root")
    open_descriptors: list = []
    try:
        repository_fd, repository_chain = _open_directory(repository_root)
        open_descriptors.append(repository_fd)
        wheel_fd, wheel_chain = _open_directory(wheelhouse_root)
        open_descriptors.append(wheel_fd)
        parent_path, name = os.path.split(destination_root)
        if not is_canonical(name):
            raise StagingError("unsafe_root", "destination_root")
        parent_fd, parent_chain = _open_directory(parent_path)
        open_descriptors.append(parent_fd)
        if any(n.casefold() == name.casefold() for n in os.listdir(parent_fd)):
            raise StagingError("destination_exists")
        # overlap is decided by directory identity, so case or path aliases cannot hide it
        if repository_chain[-1] in wheel_chain or wheel_chain[-1] in repository_chain:
            raise StagingError("overlapping_roots")
        if repository_chain[-1] in parent_chain or wheel_chain[-1] in parent_chain:
            raise StagingError("overlapping_roots")

        roots = {REPO: repository_fd, WHEELS: wheel_fd}
        planned, total, identities = [], 0, set()
        for entry in entries:  # every source is verified before anything is created
            data, signature = _read_source(roots[entry.root], entry)
            _check_pins(entry, data)
            total += len(data)
            if total > TOTAL_LIMIT:
                raise StagingError("oversized_plan")
            identities.add(signature[:2])
            planned.append((entry, data, signature))

        try:
            os.mkdir(name, 0o700, dir_fd=parent_fd)
        except FileExistsError:
            raise StagingError("destination_exists") from None
        destination_fd = os.open(name, _directory_flags(), dir_fd=parent_fd)
        open_descriptors.append(destination_fd)
        os.fchmod(destination_fd, 0o700)
        os.mkdir(CONTEXT_NAME, 0o700, dir_fd=destination_fd)
        context_fd = os.open(CONTEXT_NAME, _directory_flags(), dir_fd=destination_fd)
        open_descriptors.append(context_fd)
        os.fchmod(context_fd, 0o700)
        _write_context(context_fd, planned)

        for entry, _, signature in planned:
            _reconfirm_source(roots[entry.root], entry, signature)
        expected = {e.destination: (hashlib.sha256(d).hexdigest(), len(d)) for e, d, _ in planned}
        _checkpoint("before_final_validation", destination_root)
        _validate_output(context_fd, expected, identities)
        if os.listdir(destination_fd) != [CONTEXT_NAME]:
            raise StagingError("unexpected_file")

        record = {
            "schema": RECORD_SCHEMA, "profile": profile, "status": "COMPLETE",
            "file_count": len(planned),
            "files": [{"destination": e.destination, "source_root": e.root, "source": e.source,
                       "bytes": len(d), "sha256": expected[e.destination][0]} for e, d, _ in planned],
        }
        partial = RECORD_NAME + ".partial"
        _write_new(destination_fd, partial, (json.dumps(record, indent=2, sort_keys=True) + "\n").encode())
        _checkpoint("before_record_rename", destination_root)
        os.rename(partial, RECORD_NAME, src_dir_fd=destination_fd, dst_dir_fd=destination_fd)
        return record
    except OSError:
        raise StagingError("filesystem_error") from None
    finally:
        for descriptor in reversed(open_descriptors):
            os.close(descriptor)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage one Level 8 build context.", allow_abbrev=False)
    parser.add_argument("--profile", required=True, choices=sorted(PROFILES))
    for option in ("--repository-root", "--wheelhouse-root", "--destination-root"):
        parser.add_argument(option, required=True)
    args = parser.parse_args(argv)  # exits with status 2 on a usage error
    try:
        record = stage(args.profile, PROFILES[args.profile], args.repository_root, args.wheelhouse_root,
                       args.destination_root)
    except StagingError as failure:
        print(json.dumps({"status": "FAILED", "reason": failure.reason, "path": failure.path,
                          "output_is_valid_context": False}, sort_keys=True))
        return 1
    except Exception:
        print(json.dumps({"status": "FAILED", "reason": "internal_error", "path": "",
                          "output_is_valid_context": False}, sort_keys=True))
        return 1
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
