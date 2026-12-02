"""Linux-only checks for tests/frozen_isolated.py, and the runner for the whole Linux verifier suite.

Run by explicit file path inside the linux-verifier image, as a non-root user:

    python -I -B /work/tests/test_frozen_isolated_linux.py [--verify-imports-only]

No test discovery and no reliance on ``tests`` package resolution. An installed regular package
named ``tests`` could take precedence over a namespace package, so this runner registers its own
empty ``tests`` package object before anything is imported, loads ``frozen_isolated.py`` and the
existing synthetic suite from the files next to this one, and checks the imported file paths
before any test runs. ``tests/__init__.py`` is neither staged nor read.

Every file used by a test is synthetic and created in a temporary directory.

Exit status: 0 all required tests passed with none skipped; 1 failure; 2 precondition not met
(not Linux, running as root, wrong imports or unexpected test counts). Nothing here is a Linux
result unless it ran on Linux.
"""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
VERIFIER_PATH = HERE / "frozen_isolated.py"
EXISTING_PATH = HERE / "test_frozen_isolated.py"
EXPECTED_EXISTING_TESTS = 63
EXPECTED_LINUX_TESTS = 11

SECRET = b"CANARY-SECRET-CONTENT\n"
MODEL = "artifacts/model.bin"
MODEL_BYTES = bytes(range(256)) * 700
MANIFEST = "manifest.json"
MANIFEST_BYTES = b'{"synthetic": true}\n'
TRAIN = "data/synthetic/CANARY-train.csv"
HOLDOUT = "data/synthetic/CANARY-holdout.csv"

fi = None  # the verifier module, bound by load_modules()


class PreconditionError(RuntimeError):
    pass


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PreconditionError("cannot load " + path.name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_modules():
    """Returns (verifier, existing suite). Fails closed if any import is not the sibling file."""
    global fi
    for name in ("tests", "tests.frozen_isolated", "tests.test_frozen_isolated"):
        if name in sys.modules:
            raise PreconditionError(name + " was already imported")
    package = types.ModuleType("tests")
    package.__path__ = []  # nothing else can be resolved through this package
    sys.modules["tests"] = package
    verifier = _load_by_path("tests.frozen_isolated", VERIFIER_PATH)
    package.frozen_isolated = verifier
    existing = _load_by_path("tests.test_frozen_isolated", EXISTING_PATH)
    package.test_frozen_isolated = existing
    if Path(verifier.__file__).resolve() != VERIFIER_PATH:
        raise PreconditionError("verifier imported from an unexpected path")
    if Path(existing.__file__).resolve() != EXISTING_PATH:
        raise PreconditionError("existing suite imported from an unexpected path")
    if existing.fi is not verifier or sys.modules["tests"] is not package:
        raise PreconditionError("existing suite is bound to a different verifier module")
    fi = verifier
    return verifier, existing


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Tree:
    """A synthetic staging root with approved files and excluded canaries."""

    def __init__(self, case: unittest.TestCase):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="frozen-linux-"))
        case.addCleanup(shutil.rmtree, self.base, True)
        self.root = os.path.join(self.base, "stage")
        os.mkdir(self.root)
        self.write(MODEL, MODEL_BYTES)
        self.write(MANIFEST, MANIFEST_BYTES)
        self.write(TRAIN, SECRET)
        self.write(HOLDOUT, SECRET)

    def path(self, name: str) -> str:
        return os.path.join(self.root, name)

    def write(self, name: str, data: bytes) -> None:
        target = self.path(name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as handle:
            handle.write(data)

    def arguments(self) -> list:
        inventory = json.dumps({
            "inventory_version": "1.0.0",
            "excluded_holdout": {"path": HOLDOUT, "hashed_here": False},
            "files": {"tracked": {MODEL: sha(MODEL_BYTES), MANIFEST: sha(MANIFEST_BYTES)},
                      "local_only": {TRAIN: sha(SECRET)}},
        }).encode()

        def row(path, kind):
            return {"path": path, "class": kind, "reason": "synthetic reason"}

        classification = json.dumps({
            "classification_version": "1", "review_status": "REVIEWED", "inventory_sha256": sha(inventory),
            "entries": [row(MODEL, fi.APPROVED), row(MANIFEST, fi.APPROVED), row(TRAIN, fi.EXCLUDED_DATASET)],
            "excluded_outside_inventory": [row(HOLDOUT, fi.EXCLUDED_DATASET)],
        }).encode()
        self.write("inventory.json", inventory)
        self.write("classification.json", classification)
        return [self.root, "inventory.json", sha(inventory), "classification.json", sha(classification)]


class LinuxCase(unittest.TestCase):
    def setUp(self):
        if fi is None:
            raise PreconditionError("run this file through its own runner")
        self.tree = Tree(self)

    def outcome(self, report, path=MODEL):
        return {r["path"]: r["outcome"] for r in report["results"]}[path]

    def canary_reads(self, arguments):
        """Run the verifier while recording any os.read on a canary inode."""
        canaries = {(s.st_dev, s.st_ino) for s in (os.stat(self.tree.path(n)) for n in (TRAIN, HOLDOUT))}
        seen, real_read = [], os.read

        def watching(descriptor, count):
            status = os.fstat(descriptor)
            if (status.st_dev, status.st_ino) in canaries:
                seen.append(count)
            return real_read(descriptor, count)

        with mock.patch.object(os, "read", watching):
            report = fi.verify(*arguments)
        return report, seen


class CaseSensitivityTests(LinuxCase):
    def test_control_filesystem_keeps_case_variants_apart(self):
        self.tree.write("artifacts/Model.bin", b"other")
        first, second = os.stat(self.tree.path(MODEL)), os.stat(self.tree.path("artifacts/Model.bin"))
        self.assertNotEqual(first.st_ino, second.st_ino)
        self.assertEqual({"model.bin", "Model.bin"}, set(os.listdir(self.tree.path("artifacts"))))

    def test_coexisting_file_case_variants_are_rejected(self):
        arguments = self.tree.arguments()
        self.assertEqual(fi.verify(*arguments)["status"], "PASS")
        self.tree.write("artifacts/Model.bin", MODEL_BYTES)  # even with identical bytes
        report = fi.verify(*arguments)
        self.assertEqual((report["status"], self.outcome(report)), ("FAIL", fi.UNSAFE))

    def test_coexisting_directory_case_variants_are_rejected(self):
        arguments = self.tree.arguments()
        self.tree.write("Artifacts/model.bin", MODEL_BYTES)
        report = fi.verify(*arguments)
        self.assertEqual((report["status"], self.outcome(report)), ("FAIL", fi.UNSAFE))

    def test_negative_control_a_weakened_case_check_would_accept_the_variant(self):
        arguments = self.tree.arguments()
        self.tree.write("artifacts/Model.bin", MODEL_BYTES)

        def weakened(parent, name):
            return os.stat(name, dir_fd=parent, follow_symlinks=False)

        with mock.patch.object(fi, "_entry_status", weakened):
            self.assertEqual(self.outcome(fi.verify(*arguments)), fi.VERIFIED)
        self.assertEqual(self.outcome(fi.verify(*arguments)), fi.UNSAFE)


class NoFollowTests(LinuxCase):
    def test_kernel_no_follow_errors_map_to_unsafe(self):
        os.symlink(self.tree.path(MANIFEST), self.tree.path("file-link"))
        os.symlink("artifacts", self.tree.path("dir-link"))
        for name, flags in (("file-link", os.O_RDONLY | os.O_NOFOLLOW),
                            ("dir-link", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)):
            with self.subTest(name=name):
                with self.assertRaises(OSError) as caught:
                    os.close(os.open(self.tree.path(name), flags))
                self.assertIn(caught.exception.errno, (errno.ELOOP, errno.ENOTDIR))
                self.assertEqual(fi._os_error_outcome(caught.exception), fi.UNSAFE)

    def test_directory_descriptor_keeps_referring_to_the_opened_directory(self):
        descriptor = os.open(self.tree.path("artifacts"), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.rename(self.tree.path("artifacts"), self.tree.path("moved"))
            os.mkdir(self.tree.path("artifacts"))
            self.tree.write(MODEL, SECRET)
            handle = os.open("model.bin", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=descriptor)
            try:
                self.assertEqual(os.read(handle, 256), MODEL_BYTES[:256])
            finally:
                os.close(handle)
        finally:
            os.close(descriptor)

    def test_symlink_and_hardlink_to_an_excluded_file_are_never_read(self):
        for make in (os.symlink, os.link):
            with self.subTest(kind=make.__name__):
                self.tree = Tree(self)
                arguments = self.tree.arguments()
                os.unlink(self.tree.path(MODEL))
                make(self.tree.path(TRAIN), self.tree.path(MODEL))
                report, reads = self.canary_reads(arguments)
                self.assertEqual((self.outcome(report), reads), (fi.UNSAFE, []))
                self.assertNotIn(SECRET.decode().strip(), json.dumps(report))

    def test_negative_control_the_same_link_is_readable_without_the_protections(self):
        os.unlink(self.tree.path(MODEL))
        os.symlink(self.tree.path(TRAIN), self.tree.path(MODEL))
        with open(self.tree.path(MODEL), "rb") as handle:  # a naive reader follows the link
            self.assertEqual(handle.read(), SECRET)


class ExclusionTests(LinuxCase):
    def test_excluded_names_reach_no_open_or_stat_call(self):
        arguments = self.tree.arguments()
        seen = []

        def recording(real):
            def call(path, *args, **kwargs):
                if isinstance(path, (str, bytes)):
                    seen.append(os.fsdecode(path))
                return real(path, *args, **kwargs)
            return call

        with mock.patch.object(os, "stat", recording(os.stat)), mock.patch.object(os, "open", recording(os.open)):
            report = fi.verify(*arguments)
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(seen)
        self.assertEqual([n for n in seen if "CANARY" in n or n in ("data", "synthetic")], [])


class ProcessExitTests(LinuxCase):
    FLAGS = ("--staging-root", "--inventory", "--inventory-sha256", "--classification", "--classification-sha256")

    def run_process(self, argv):
        return subprocess.run([sys.executable, "-I", "-B", str(VERIFIER_PATH), *argv], capture_output=True,
                              timeout=60, cwd=self.tree.base)

    def command(self):
        return [item for pair in zip(self.FLAGS, self.tree.arguments()) for item in pair]

    def test_real_process_exit_status_for_pass_and_failure(self):
        argv = self.command()
        passed = self.run_process(argv)
        self.assertEqual((passed.returncode, json.loads(passed.stdout)["status"]), (0, "PASS"))
        self.tree.write(MODEL, b"changed")
        failed = self.run_process(argv)
        self.assertEqual((failed.returncode, json.loads(failed.stdout)["status"]), (1, "FAIL"))
        self.assertNotIn(SECRET.strip(), passed.stdout + passed.stderr + failed.stdout + failed.stderr)

    def test_real_process_exit_status_for_usage_errors(self):
        argv = self.command()
        for incomplete in ([], argv[2:], argv[:-2]):
            with self.subTest(arguments=len(incomplete)):
                done = self.run_process(incomplete)
                self.assertEqual((done.returncode, done.stdout), (2, b""))


def main(argv: list | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv not in ([], ["--verify-imports-only"]):
        print("usage: test_frozen_isolated_linux.py [--verify-imports-only]")
        return 2
    if not sys.platform.startswith("linux"):
        print("NOT RUN: Linux is required")
        return 2
    if os.geteuid() == 0:
        print("NOT RUN: a non-root user is required (a permission assertion is bypassed as root)")
        return 2
    try:
        verifier, existing = load_modules()
    except PreconditionError as problem:
        print("NOT RUN:", problem)
        return 2
    print("imported verifier:", verifier.__file__)
    print("imported existing suite:", existing.__file__)
    print("this module:", Path(__file__).resolve())
    loader = unittest.defaultTestLoader
    old = loader.loadTestsFromModule(existing)
    new = loader.loadTestsFromModule(sys.modules[__name__])
    counts = (old.countTestCases(), new.countTestCases())
    print("tests loaded (existing, linux):", counts)
    if counts != (EXPECTED_EXISTING_TESTS, EXPECTED_LINUX_TESTS):
        print("NOT RUN: unexpected test counts")
        return 2
    if argv:
        print("imports verified; no test was run")
        return 0
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([old, new]))
    complete = result.testsRun == sum(counts)
    clean = not (result.skipped or result.expectedFailures or result.unexpectedSuccesses)
    passed = result.wasSuccessful() and complete and clean
    print("LINUX VERIFIER RESULT:", "PASS" if passed else "FAIL", "ran", result.testsRun,
          "skipped", len(result.skipped))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
