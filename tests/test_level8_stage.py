"""Synthetic tests for packaging/level8_stage.py. Standard library only.

Run by explicit file path (not as ``tests.test_level8_stage``, which would execute the package):

    LEVEL8_STAGE_TEST_ROOT=/absolute/private/dir python3 -I -B tests/test_level8_stage.py -v

Every source file is synthetic, created under LEVEL8_STAGE_TEST_ROOT. No project artifact, lock,
source or prepared wheel is opened; the only project file loaded is the staging tool itself.
Runs go through the production ``stage`` function: the built-in source-to-destination mappings are
kept and only the pins are replaced by pins of the synthetic bytes. A passing test removes its own
fixture directory; a failing one leaves it for inspection. Fixture paths are listed in
LEVEL8_STAGE_TEST_ROOT/fixtures.txt.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOL_PATH = Path(__file__).resolve().parents[1] / "packaging" / "level8_stage.py"
_spec = importlib.util.spec_from_file_location("level8_stage", TOOL_PATH)
st = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = st
_spec.loader.exec_module(st)

FIXTURE_ROOT = os.environ.get("LEVEL8_STAGE_TEST_ROOT", "")

# The approved inventories, written out independently of the tool: (source root, source, destination).
R, W = "repository", "wheelhouse"
_MODULES = ("level7_runtime level7_service level8_explain level8_worker level8_dispatch level8_schemas "
            "level8_service level8_compare").split()
_ARTIFACTS = ("artifacts/v4/level6_preprocessor.json", "artifacts/v4/level6_selected_model.pt",
              "artifacts/v4/level7_deploy_handoff.json")
_M = "-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
_N = "-cp315-cp315-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
_RUNTIME_WHEELS = (
    "captum-0.9.0-py3-none-any.whl", "contourpy-1.4.0" + _M, "cycler-0.12.1-py3-none-any.whl",
    "fonttools-4.68.0" + _N, "kiwisolver-1.5.1" + _N, "matplotlib-3.11.2" + _M,
    "packaging-26.3-py3-none-any.whl", "pillow-13.0.0" + _M, "pyparsing-3.3.3-py3-none-any.whl",
    "tqdm-4.70.1-py3-none-any.whl")
_TEST_WHEELS = ("certifi-2026.11.20-py3-none-any.whl", "httpcore-1.0.9-py3-none-any.whl",
                "httpx-0.28.1-py3-none-any.whl")


def _same(*paths):
    return [(R, p, p) for p in paths]


APPROVED = {
    "A": set(_same("Dockerfile.level8", "requirements-level8.lock")
             + [(R, "src/%s.py" % m, "app/%s.py" % m) for m in _MODULES]
             + [(R, a, "app/" + a) for a in _ARTIFACTS]
             + [(R, "packaging/level8/serving-manifest.json", "app/serving-manifest.json")]
             + [(W, "runtime/" + n, "wheelhouse/" + n) for n in _RUNTIME_WHEELS]),
    "B": set(_same("Dockerfile.level8-verify", "tests/frozen_isolated.py", "tests/test_frozen_isolated.py",
                   "tests/test_frozen_isolated_linux.py")),
    "C": set(_same("Dockerfile.level8-verify", "tests/test_level8_image.py", "requirements-level8-test.lock")
             + [(W, "test/" + n, "wheelhouse-test/" + n) for n in _TEST_WHEELS]),
    "D": set(_same("Dockerfile.level8-verify")
             + [(R, "tests/frozen_isolated.py", "verifier/frozen_isolated.py"),
                (R, "serving-manifest.json", "staging/serving-manifest.json"),
                (R, "frozen-hashes.json", "staging/frozen-hashes.json"),
                (R, "verification/level8/frozen_classification.json", "staging/frozen_classification.json")]
             + [(R, a, "staging/" + a) for a in _ARTIFACTS]),
}
COUNTS = {"A": 24, "B": 4, "C": 6, "D": 8}
MODULE_SOURCE = "src/level7_runtime.py"  # a blob-pinned entry of profile A
ARTIFACT_SOURCE = _ARTIFACTS[1]          # a sha256-pinned entry of profiles A and D


def content(source: str) -> bytes:
    return b"SYNTHETIC FIXTURE for " + source.encode() + b"\n"


def blob_of(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def sha_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def synthetic(profile: str) -> tuple:
    """The built-in entries with only their pins replaced by those of the synthetic bytes."""
    out = []
    for e in st.PROFILES[profile]:
        data = content(e.source)
        out.append(dataclasses.replace(e, blob=blob_of(data) if e.blob else None,
                                       sha256=sha_of(data) if e.sha256 else None))
    return tuple(out)


def change(entries: tuple, of_source: str, /, **fields) -> tuple:
    """``entries`` with the given fields replaced on the entry whose source is ``of_source``."""
    assert any(e.source == of_source for e in entries)
    return tuple(dataclasses.replace(e, **fields) if e.source == of_source else e for e in entries)


class Case(unittest.TestCase):
    def run(self, result=None):
        result = result or self.defaultTestResult()
        before = len(result.failures) + len(result.errors)
        self._bases: list = []
        outcome = super().run(result)
        if len(result.failures) + len(result.errors) == before:
            for base in self._bases:  # only the exact directories this test created
                shutil.rmtree(base)
        return outcome

    def setUp(self):
        self.fresh()

    def fresh(self):
        self.base = tempfile.mkdtemp(prefix="case-", dir=FIXTURE_ROOT)
        self._bases.append(self.base)
        with open(os.path.join(FIXTURE_ROOT, "fixtures.txt"), "a", encoding="utf-8") as ledger:
            ledger.write(self.base + "\n")
        self.repo = os.path.join(self.base, "repo")
        self.wheels = os.path.join(self.base, "wheels")
        self.out = os.path.join(self.base, "out")
        for directory in (self.repo, self.wheels, self.out):
            os.mkdir(directory)
        self.destination = os.path.join(self.out, "staged")
        for profile in st.PROFILES.values():
            for e in profile:
                self.write(self.source_path(e.source, e.root), content(e.source))

    def source_path(self, source, root=R):
        return os.path.join(self.repo if root == R else self.wheels, source)

    def write(self, path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data)

    def stage(self, profile="A", entries=None, **roots):
        return st.stage(profile, synthetic(profile) if entries is None else entries,
                        roots.get("repo", self.repo), roots.get("wheels", self.wheels),
                        roots.get("destination", self.destination))

    def assert_fails(self, reason, profile="A", entries=None, created=False, **roots):
        with self.assertRaises(st.StagingError) as caught:
            self.stage(profile, entries, **roots)
        self.assertEqual(caught.exception.reason, reason, str(caught.exception))
        if not roots:
            self.assertEqual(os.path.lexists(self.destination), created)
        self.assert_not_complete(roots.get("destination", self.destination))

    def assert_not_complete(self, destination):
        self.assertFalse(os.path.lexists(os.path.join(destination, "STAGING-COMPLETE.json")))

    def files_under(self, top):
        found, folders = set(), set()
        for directory, names, files in os.walk(top):  # synthetic output only
            for name in names:
                folders.add(os.path.relpath(os.path.join(directory, name), top))
            for name in files:
                found.add(os.path.relpath(os.path.join(directory, name), top))
        return found, folders

    def at(self, stage_name, action, path=None):
        done = []

        def checkpoint(current, where):
            if current == stage_name and (path is None or where == path) and not done:
                done.append(True)
                action()

        return mock.patch.object(st, "_checkpoint", checkpoint), done


class InventoryTests(Case):
    def test_builtin_profiles_equal_the_approved_inventories(self):
        self.assertEqual(st.EXPECTED_COUNTS, COUNTS)
        for name, approved in APPROVED.items():
            with self.subTest(profile=name):
                triples = [(e.root, e.source, e.destination) for e in st.PROFILES[name]]
                self.assertEqual((len(triples), len(set(triples)), set(triples)),
                                 (COUNTS[name], COUNTS[name], approved))
                self.assertTrue(all(e.blob or e.sha256 for e in st.PROFILES[name]))
                st.validate_plan(name, st.PROFILES[name])
        for name, entries in st.PROFILES.items():
            for e in entries:
                self.assertNotIn(e.source.split("/")[0].casefold(), ("data", "reports", "models", "evidence"))

    def test_each_profile_stages_exactly_its_inventory(self):
        for name in APPROVED:
            with self.subTest(profile=name):
                self.fresh()
                record = self.stage(name)
                context = os.path.join(self.destination, "context")
                expected = {d for _, _, d in APPROVED[name]}
                files, folders = self.files_under(context)
                self.assertEqual((files, len(files)), (expected, COUNTS[name]))
                self.assertEqual(folders, {"/".join(d.split("/")[:i]) for d in expected
                                           for i in range(1, d.count("/") + 1)})
                for _, source, destination in APPROVED[name]:
                    path = os.path.join(context, destination)
                    status = os.lstat(path)
                    self.assertEqual((Path(path).read_bytes(), stat.S_IMODE(status.st_mode), status.st_nlink),
                                     (content(source), 0o600, 1))
                for folder in folders | {".", ".."}:
                    self.assertEqual(stat.S_IMODE(os.stat(os.path.join(context, folder)).st_mode), 0o700)
                self.assertEqual(sorted(os.listdir(self.destination)), ["STAGING-COMPLETE.json", "context"])
                stored = json.loads(Path(self.destination, "STAGING-COMPLETE.json").read_text())
                self.assertEqual(stored, record)
                self.assertEqual((record["status"], record["profile"], record["file_count"]),
                                 ("COMPLETE", name, COUNTS[name]))

    def test_destination_files_are_independent_of_their_sources(self):
        self.stage()
        source = self.source_path(MODULE_SOURCE)
        copy = os.path.join(self.destination, "context", "app", "level7_runtime.py")
        self.assertNotEqual(os.stat(source).st_ino, os.stat(copy).st_ino)
        self.write(copy, b"changed copy")
        self.assertEqual(Path(source).read_bytes(), content(MODULE_SOURCE))
        self.write(source, b"changed source")
        self.assertEqual(Path(copy).read_bytes(), b"changed copy")


class PlanTests(Case):
    def untouched(self):
        """No directory may be opened or source read for a plan that is rejected."""
        refuse = mock.Mock(side_effect=AssertionError("filesystem access for a rejected plan"))
        return mock.patch.multiple(st, _open_directory=refuse, _read_source=refuse)

    def assert_plan_rejected(self, reason, entries, profile="A"):
        with self.untouched():
            self.assert_fails(reason, profile, entries)

    def test_unknown_profile_and_wrong_entry_counts(self):
        self.assert_plan_rejected("unknown_profile", synthetic("A"), "E")
        for name in APPROVED:
            entries = synthetic(name)
            self.assert_plan_rejected("unexpected_entry_count", entries[:-1], name)
            self.assert_plan_rejected("unexpected_entry_count", entries + entries[:1], name)
        self.assert_plan_rejected("unexpected_entry_count", synthetic("D"), "A")

    def test_unauthorized_sources_are_rejected_before_any_filesystem_access(self):
        canary = "data/v1/processed/test.csv"
        self.write(self.source_path(canary), b"SYNTHETIC CANARY")
        for source in (canary, "artifacts/v4/level6_source_preview.pt", "tests/__init__.py",
                       "artifacts/v2/level5_features_handoff.json", "serving-manifest.json"):
            with self.subTest(source=source):
                self.assert_plan_rejected("unauthorized_path", change(synthetic("A"), MODULE_SOURCE, source=source))
        wrong_root = change(synthetic("A"), MODULE_SOURCE, root=W)
        self.assert_plan_rejected("unauthorized_path", wrong_root)
        for source in ("/etc/hosts", "../repo/" + MODULE_SOURCE, "src/../data/x", "src//x", ""):
            with self.subTest(source=source):
                self.assert_plan_rejected("noncanonical_source", change(synthetic("A"), MODULE_SOURCE, source=source))

    def test_unsafe_destination_spellings(self):
        for destination in ("../escape.py", "/abs.py", "app/../../x", "app//x.py", "app/./x.py",
                            "app\\x.py", ".hidden", "app/x.py.", "app/x.py/", "", None):
            with self.subTest(destination=destination):
                self.assert_plan_rejected("unsafe_destination",
                                          change(synthetic("A"), MODULE_SOURCE, destination=destination))

    def test_destination_collisions(self):
        for destination in ("app/level7_service.py", "app/Level7_Service.py", "APP/level7_runtime.py",
                            "app", "app/level7_service.py/child"):
            with self.subTest(destination=destination):
                self.assert_plan_rejected("destination_collision",
                                          change(synthetic("A"), MODULE_SOURCE, destination=destination))

    def test_only_the_approved_mapping_is_accepted(self):
        self.assert_plan_rejected("unauthorized_path",
                                  change(synthetic("A"), MODULE_SOURCE, destination="app/other.py"))
        duplicated = synthetic("A")[:-1] + synthetic("A")[:1]
        self.assert_plan_rejected("destination_collision", duplicated)

    def test_missing_or_malformed_pins_and_limits(self):
        for reason, fields in (("missing_pin", {"blob": None, "sha256": None}),
                               ("malformed_pin", {"blob": "A" * 40}), ("malformed_pin", {"sha256": "0" * 63}),
                               ("malformed_limit", {"limit": 0}), ("malformed_limit", {"limit": 1 << 40})):
            with self.subTest(fields=fields):
                self.assert_plan_rejected(reason, change(synthetic("A"), MODULE_SOURCE, **fields))


class SourceTests(Case):
    def test_missing_source(self):
        os.unlink(self.source_path(MODULE_SOURCE))
        self.assert_fails("missing_source")
        self.fresh()
        os.unlink(self.source_path("runtime/" + _RUNTIME_WHEELS[-1], W))
        self.assert_fails("missing_source")

    def test_incorrect_expected_sha256(self):
        self.assert_fails("sha256_mismatch", entries=change(synthetic("A"), ARTIFACT_SOURCE, sha256="0" * 64))
        self.write(self.source_path(ARTIFACT_SOURCE), content(ARTIFACT_SOURCE) + b"x")
        self.assert_fails("sha256_mismatch")

    def test_incorrect_expected_git_blob(self):
        self.assert_fails("git_blob_mismatch", entries=change(synthetic("A"), MODULE_SOURCE, blob="0" * 40))
        self.write(self.source_path(MODULE_SOURCE), content(MODULE_SOURCE) + b"x")
        self.assert_fails("git_blob_mismatch")

    def test_every_pin_of_a_doubly_pinned_source_is_required(self):
        self.assert_fails("git_blob_mismatch", "D", change(synthetic("D"), "frozen-hashes.json", blob="0" * 40))
        self.assert_fails("sha256_mismatch", "D", change(synthetic("D"), "frozen-hashes.json", sha256="0" * 64))

    def test_wrong_case_file_and_directory(self):
        os.rename(self.source_path(MODULE_SOURCE), self.source_path("src/Level7_runtime.py"))
        self.assert_fails("wrong_case")
        self.fresh()
        os.rename(os.path.join(self.repo, "src"), os.path.join(self.repo, "SRC"))
        self.assert_fails("wrong_case")

    def test_symlink_file(self):
        path, elsewhere = self.source_path(MODULE_SOURCE), os.path.join(self.base, "elsewhere")
        os.rename(path, elsewhere)  # same bytes, so only the link can cause rejection
        os.symlink(elsewhere, path)
        self.assert_fails("symlink")

    def test_symlink_directory(self):
        elsewhere = os.path.join(self.base, "elsewhere")
        os.rename(os.path.join(self.repo, "src"), elsewhere)
        os.symlink(elsewhere, os.path.join(self.repo, "src"))
        self.assert_fails("symlink")

    def test_hard_linked_source(self):
        os.link(self.source_path(MODULE_SOURCE), os.path.join(self.base, "second-name"))
        self.assert_fails("hard_linked")

    def test_nonregular_sources(self):
        for make in (os.mkdir, os.mkfifo):
            with self.subTest(kind=make.__name__):
                self.fresh()
                os.unlink(self.source_path(MODULE_SOURCE))
                make(self.source_path(MODULE_SOURCE))
                self.assert_fails("not_a_regular_file")

    def test_oversized_source_with_matching_pins(self):
        data = b"x" * (st.SOURCE_LIMIT + 1)
        self.write(self.source_path(MODULE_SOURCE), data)
        self.assert_fails("oversized", entries=change(synthetic("A"), MODULE_SOURCE, blob=blob_of(data)))

    def replace_with_same_bytes(self):
        spare = os.path.join(self.base, "spare")
        self.write(spare, content(MODULE_SOURCE))
        os.replace(spare, self.source_path(MODULE_SOURCE))

    def test_source_identity_changes_around_the_read(self):
        def append():
            with open(self.source_path(MODULE_SOURCE), "ab") as handle:
                handle.write(b"more")

        for moment, action in (("after_lstat", self.replace_with_same_bytes),
                               ("after_read", self.replace_with_same_bytes), ("after_read", append)):
            with self.subTest(moment=moment, action=action.__name__):
                self.fresh()
                patch, done = self.at(moment, action, MODULE_SOURCE)
                with patch:
                    self.assert_fails("source_identity_changed")
                self.assertEqual(done, [True])

    def test_source_replaced_after_it_was_copied(self):
        patch, done = self.at("after_write", self.replace_with_same_bytes)
        with patch:
            self.assert_fails("source_identity_changed", created=True)
        self.assertEqual(done, [True])


class RootTests(Case):
    def test_existing_output_is_never_reused_or_overwritten(self):
        def directory(path):
            os.mkdir(path)
            self.write(os.path.join(path, "keep"), b"keep")

        makers = {"directory": directory, "file": lambda p: self.write(p, b"keep"),
                  "symlink": lambda p: os.symlink(self.repo, p),
                  "dangling_symlink": lambda p: os.symlink("/nonexistent-target", p),
                  "case_variant": lambda p: os.mkdir(os.path.join(self.out, "STAGED"))}
        for label, make in makers.items():
            with self.subTest(kind=label):
                self.fresh()
                make(self.destination)
                before = sorted(os.listdir(self.out))
                linked = os.readlink(self.destination) if os.path.islink(self.destination) else None
                with self.assertRaises(st.StagingError) as caught:
                    self.stage()
                # a link at the destination is already refused by the canonical-root check
                self.assertEqual(caught.exception.reason,
                                 "unsafe_root" if label.endswith("symlink") else "destination_exists")
                self.assertEqual(sorted(os.listdir(self.out)), before)
                if linked is not None:
                    self.assertEqual(os.readlink(self.destination), linked)
                    self.assertNotIn("context", os.listdir(self.repo))
                if label == "directory":
                    self.assertEqual(os.listdir(self.destination), ["keep"])

    def test_overlapping_roots(self):
        inside_repo = os.path.join(self.repo, "wheels-inside")
        os.mkdir(inside_repo)
        cases = (
            {"destination": os.path.join(self.repo, "staged")},
            {"destination": os.path.join(self.repo, "src", "staged")},
            {"destination": os.path.join(self.wheels, "staged")},
            {"destination": os.path.join(self.wheels, "runtime", "staged")},
            {"wheels": self.repo},
            {"wheels": inside_repo},
            {"repo": os.path.join(self.wheels, "runtime")},
        )
        for roots in cases:
            with self.subTest(roots=sorted(roots)):
                self.assert_fails("overlapping_roots", **roots)

    def test_unsafe_root_spellings(self):
        link = os.path.join(self.base, "repo-link")
        os.symlink(self.repo, link)
        out_link = os.path.join(self.base, "out-link")
        os.symlink(self.out, out_link)
        home = os.path.realpath(os.path.expanduser("~"))
        for roots in ({"repo": "repo"}, {"repo": "/"}, {"repo": home}, {"repo": link},
                      {"repo": self.repo + "/"}, {"repo": self.repo + "/../repo"}, {"wheels": ""},
                      {"destination": "relative"}, {"destination": os.path.join(out_link, "staged")},
                      {"destination": os.path.join(self.out, "..bad")}):
            with self.subTest(roots=roots):
                with self.assertRaises(st.StagingError) as caught:
                    self.stage(**roots)
                self.assertEqual(caught.exception.reason, "unsafe_root")
                self.assertFalse(os.path.lexists(self.destination))

    def test_wrong_case_roots(self):
        for roots in ({"repo": os.path.join(self.base, "REPO")},
                      {"destination": os.path.join(self.base, "OUT", "staged")}):
            with self.subTest(roots=roots):
                with self.assertRaises(st.StagingError) as caught:
                    self.stage(**roots)
                self.assertIn(caught.exception.reason, ("wrong_case", "unsafe_root", "missing_source"))
                self.assertFalse(os.path.lexists(self.destination))


class OutputTests(Case):
    def context(self, *parts):
        return os.path.join(self.destination, "context", *parts)

    def tampered(self, reason, action):
        patch, done = self.at("before_final_validation", action)
        with patch:
            self.assert_fails(reason, created=True)
        self.assertEqual(done, [True])

    def test_unexpected_staged_file(self):
        self.tampered("unexpected_file", lambda: self.write(self.context("app", "extra.py"), b"x"))
        self.fresh()
        self.tampered("unexpected_file", lambda: self.write(os.path.join(self.destination, "extra"), b"x"))

    def test_unexpected_staged_directory(self):
        self.tampered("unexpected_directory", lambda: os.mkdir(self.context("app", "extra"), 0o700))

    def test_changed_removed_and_relinked_staged_files(self):
        target = ("app", "level7_runtime.py")
        self.tampered("output_content_mismatch", lambda: self.write(self.context(*target), b"changed"))
        self.fresh()
        self.tampered("incomplete_output", lambda: os.unlink(self.context(*target)))
        for make in (os.symlink, os.link):
            with self.subTest(kind=make.__name__):
                self.fresh()

                def relink(make=make):
                    os.unlink(self.context(*target))
                    make(self.source_path(MODULE_SOURCE), self.context(*target))

                self.tampered("unsafe_output_file", relink)

    def test_changed_staged_permissions(self):
        self.tampered("unexpected_permissions", lambda: os.chmod(self.context("app", "level7_runtime.py"), 0o644))

    def test_partial_failure_leaves_no_completion_record_and_is_not_reused(self):
        written = []

        def fail_third(stage_name, path):
            if stage_name == "after_write":
                written.append(path)
                if len(written) == 3:
                    raise OSError("injected")

        with mock.patch.object(st, "_checkpoint", fail_third):
            self.assert_fails("filesystem_error", created=True)
        self.assertEqual(len(self.files_under(self.context())[0]), 3)  # retained, not deleted
        self.assertEqual(os.listdir(self.destination), ["context"])
        self.assert_fails("destination_exists", created=True)

    def test_failure_just_before_completion_leaves_only_the_partial_record(self):
        def fail():
            raise OSError("injected")

        patch, done = self.at("before_record_rename", fail)
        with patch:
            self.assert_fails("filesystem_error", created=True)
        self.assertEqual((done, sorted(os.listdir(self.destination))),
                         ([True], ["STAGING-COMPLETE.json.partial", "context"]))


class CommandLineTests(Case):
    def argv(self, profile):
        return ["--profile", profile, "--repository-root", self.repo, "--wheelhouse-root", self.wheels,
                "--destination-root", self.destination]

    def test_real_pins_reject_synthetic_bytes_and_report_failure(self):
        for profile in APPROVED:
            with self.subTest(profile=profile):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(st.main(self.argv(profile)), 1)
                report = json.loads(out.getvalue())
                self.assertEqual((report["status"], report["output_is_valid_context"]), ("FAILED", False))
                self.assertIn(report["reason"], ("sha256_mismatch", "git_blob_mismatch"))
                self.assertFalse(os.path.lexists(self.destination))

    def test_usage_errors_exit_two_and_nothing_has_a_default(self):
        full = self.argv("A")
        for argv in ([], full[2:], full[:-2], ["--profile", "E", *full[2:]], ["--prof", *full[1:]]):
            with self.subTest(arguments=len(argv)):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    st.main(argv)
                self.assertEqual(caught.exception.code, 2)
        self.assertFalse(os.path.lexists(self.destination))


class NegativeControlTests(Case):
    """Each disables one production check and shows the hostile fixture then gets through, so the
    corresponding rejection test depends on that check."""

    def test_without_the_link_count_check_a_hard_link_is_accepted(self):
        os.link(self.source_path(MODULE_SOURCE), os.path.join(self.base, "second-name"))
        with mock.patch.object(st, "_check_link_count", lambda *a: None):
            self.assertEqual(self.stage()["status"], "COMPLETE")

    def test_without_the_pin_check_wrong_bytes_are_accepted(self):
        self.write(self.source_path(ARTIFACT_SOURCE), b"not the approved bytes")
        with mock.patch.object(st, "_check_pins", lambda *a: None):
            self.assertEqual(self.stage()["status"], "COMPLETE")

    def test_without_the_exact_case_check_a_case_alias_is_accepted(self):
        os.rename(self.source_path(MODULE_SOURCE), self.source_path("src/Level7_runtime.py"))
        insensitive = os.path.exists(self.source_path(MODULE_SOURCE))

        def weakened(parent, name, path):
            return os.stat(name, dir_fd=parent, follow_symlinks=False)

        with mock.patch.object(st, "_exact_entry", weakened):
            if insensitive:
                self.assertEqual(self.stage()["status"], "COMPLETE")
            else:  # a case-sensitive filesystem rejects the alias by itself
                with self.assertRaises((st.StagingError, FileNotFoundError)):
                    self.stage()

    def test_without_output_validation_an_extra_file_is_accepted(self):
        extra = os.path.join(self.destination, "context", "app", "extra.py")
        patch, _ = self.at("before_final_validation", lambda: self.write(extra, b"x"))
        with patch, mock.patch.object(st, "_validate_output", lambda *a: None):
            self.assertEqual(self.stage()["status"], "COMPLETE")
        self.assertTrue(os.path.exists(extra))


def setUpModule():
    if not (os.path.isabs(FIXTURE_ROOT) and os.path.realpath(FIXTURE_ROOT) == FIXTURE_ROOT
            and os.path.isdir(FIXTURE_ROOT)):
        raise RuntimeError("LEVEL8_STAGE_TEST_ROOT must name an existing canonical absolute directory")


if __name__ == "__main__":
    unittest.main()
