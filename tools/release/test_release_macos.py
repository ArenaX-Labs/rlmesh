"""Exercise macOS signing policy on Linux with mocked Apple commands."""

import os
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SECRETS = (
    "APPLE_DEVELOPER_ID_P12",
    "APPLE_DEVELOPER_ID_P12_PASSWORD",
    "APPLE_TEAM_ID",
    "APPLE_NOTARY_KEY",
    "APPLE_NOTARY_KEY_ID",
    "APPLE_NOTARY_ISSUER_ID",
)


class SigningTests(unittest.TestCase):
    def setUp(self):
        scratch = pathlib.Path.home() / ".cache/rlmesh-release/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        (self.root / "target/macos-universal").mkdir(parents=True)
        (self.root / "bin").mkdir()
        self.env = dict(
            os.environ,
            RUNNER_TEMP=str(self.root),
            GITHUB_REF="refs/tags/v1.2.3",
            GITHUB_OUTPUT=str(self.root / "output"),
            RLMESH_ALLOW_UNSIGNED_MACOS="",
            PATH=str(self.root / "bin") + os.pathsep + os.environ["PATH"],
        )
        for secret in SECRETS:
            self.env[secret] = ""
        for command in ("codesign", "security", "ditto", "xcrun"):
            path = self.root / "bin" / command
            path.write_text("""#!/usr/bin/env bash
printf '%s\\n' "$(basename "$0") $*" >> "$RUNNER_TEMP/commands"
case "$(basename "$0") $*" in
  "security find-identity"*) echo '1) ABC "Developer ID Application: Fixture (TEAM)"' ;;
  "security list-keychains -d user") echo '    "/Users/runner/Library/Keychains/login.keychain-db"' ;;
  "xcrun notarytool submit"*) echo '{"id":"fixture-submission","status":"Invalid"}'; exit 1 ;;
  "xcrun notarytool log"*) echo '{"fixture":"failure log"}' > "${!#}" ;;
esac
""")
            path.chmod(0o700)

    def invoke(self, mode="sign", *paths):
        return subprocess.run(
            ["bash", str(ROOT / "tools/release/release-macos-sign.sh"), mode, *paths],
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=10,
        )

    def credentials(self):
        self.env.update(dict.fromkeys(SECRETS, "fixture"))
        self.env["APPLE_DEVELOPER_ID_P12"] = "Zml4dHVyZQ=="
        self.env["APPLE_TEAM_ID"] = "TEAM"

    def test_each_missing_secret_fails_tag_without_override(self):
        for secret in SECRETS:
            self.credentials()
            self.env[secret] = ""
            result = self.invoke()
            self.assertNotEqual(result.returncode, 0, secret)
            self.assertIn("::error::", result.stderr)
        self.assertFalse((self.root / "commands").exists())

    def test_explicit_override_ad_hoc_signs_and_skips_notary(self):
        self.env["RLMESH_ALLOW_UNSIGNED_MACOS"] = "true"
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("::warning::", result.stdout)
        self.assertIn("codesign --force --sign -", (self.root / "commands").read_text())
        self.assertEqual(
            (self.root / "output").read_text(), "signed=false\nnotarize=false\n"
        )

    def test_keys_are_exclusive_private_and_invalid_submission_gets_log(self):
        self.credentials()
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ("rlmesh-signing.p12", "rlmesh-notary.p8"):
            self.assertEqual((self.root / name).stat().st_mode & 0o777, 0o600)
        self.assertNotEqual(
            self.invoke().returncode, 0, "existing key files must be refused"
        )
        result = self.invoke("notarize")
        self.assertNotEqual(result.returncode, 0)
        calls = (self.root / "commands").read_text()
        self.assertIn("--timeout 15m", calls)
        self.assertIn("notarytool log fixture-submission", calls)
        self.assertTrue(
            (self.root / "target/macos-universal/notarization-log.json").exists()
        )
        self.assertEqual(self.invoke("cleanup").returncode, 0)
        self.assertFalse((self.root / "rlmesh-notary.p8").exists())

    def test_named_binaries_sign_with_the_identifier_and_keep_their_evidence(self):
        self.credentials()
        (self.root / "target/macos-cli").mkdir(parents=True)
        self.env["RLMESH_CODESIGN_IDENTIFIER"] = "dev.rlmesh.cli"
        result = self.invoke("sign", "target/macos-cli/rlmesh")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "commands").read_text()
        self.assertIn(
            "--options runtime --timestamp --identifier dev.rlmesh.cli target/macos-cli/rlmesh",
            calls,
        )
        self.assertEqual(
            (self.root / "output").read_text(), "signed=true\nnotarize=true\n"
        )
        self.assertNotEqual(self.invoke("notarize").returncode, 0)
        self.assertNotEqual(self.invoke("notarize", "a", "b").returncode, 0)
        result = self.invoke("notarize", "target/macos-cli/rlmesh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "ditto -c -k --keepParent target/macos-cli/rlmesh",
            (self.root / "commands").read_text(),
        )
        self.assertTrue((self.root / "target/macos-cli/notarization-log.json").exists())

    def test_optional_notarization_signs_with_the_certificate_alone(self):
        self.credentials()
        for secret in SECRETS[3:]:
            self.env[secret] = ""
        self.env["RLMESH_MACOS_NOTARIZE"] = "optional"
        result = self.invoke("sign", "target/macos-cli/rlmesh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.root / "output").read_text(), "signed=true\nnotarize=false\n"
        )
        self.assertIn(
            "--sign Developer ID Application: Fixture (TEAM) --options runtime",
            (self.root / "commands").read_text(),
        )
        self.assertTrue((self.root / "rlmesh-signing.p12").exists())
        self.assertFalse((self.root / "rlmesh-notary.p8").exists())

    def test_the_intermediate_is_imported_and_searched_before_the_identity_lookup(self):
        self.credentials()
        result = self.invoke("sign", "target/macos-cli/rlmesh")
        self.assertEqual(result.returncode, 0, result.stderr)
        keychain = f"{self.root}/rlmesh-signing.keychain-db"
        login = "/Users/runner/Library/Keychains/login.keychain-db"
        calls = (self.root / "commands").read_text().splitlines()
        p12 = calls.index(
            f"security import {self.root}/rlmesh-signing.p12 -k {keychain} -P fixture -T /usr/bin/codesign"
        )
        intermediate = calls.index(
            f"security import {ROOT}/tools/release/apple/DeveloperIDG2CA.cer -k {keychain}"
        )
        searched = calls.index(f"security list-keychains -d user -s {keychain} {login}")
        lookup = next(
            i
            for i, call in enumerate(calls)
            if call.startswith("security find-identity")
        )
        self.assertLess(p12, intermediate)
        self.assertLess(intermediate, searched)
        self.assertLess(searched, lookup)
        self.assertEqual(self.invoke("cleanup").returncode, 0)
        calls = (self.root / "commands").read_text().splitlines()
        self.assertIn(f"security list-keychains -d user -s {login}", calls)
        self.assertFalse((self.root / "rlmesh-keychain-search-list").exists())

    def test_a_changed_intermediate_is_refused(self):
        self.credentials()
        scripts = self.root / "tools/release"
        (scripts / "apple").mkdir(parents=True)
        script = scripts / "release-macos-sign.sh"
        script.write_text((ROOT / "tools/release/release-macos-sign.sh").read_text())
        (scripts / "apple/DeveloperIDG2CA.cer").write_bytes(b"not apple")
        result = subprocess.run(
            ["bash", str(script), "sign", "target/macos-cli/rlmesh"],
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pinned SHA-256", result.stderr)
        self.assertNotIn("security find-identity", (self.root / "commands").read_text())

    def test_optional_notarization_refuses_a_partial_notary_key(self):
        self.env["RLMESH_MACOS_NOTARIZE"] = "optional"
        for secret in SECRETS[3:]:
            self.credentials()
            self.env[secret] = ""
            result = self.invoke("sign", "target/macos-cli/rlmesh")
            self.assertNotEqual(result.returncode, 0, secret)
            self.assertIn("::error::", result.stderr)
        self.assertFalse((self.root / "commands").exists())

    def test_optional_notarization_still_requires_the_certificate(self):
        self.env["RLMESH_MACOS_NOTARIZE"] = "optional"
        for secret in SECRETS[:3]:
            self.credentials()
            for notary in SECRETS[3:]:
                self.env[notary] = ""
            self.env[secret] = ""
            result = self.invoke("sign", "target/macos-cli/rlmesh")
            self.assertNotEqual(result.returncode, 0, secret)
            self.assertIn("::error::", result.stderr)
        self.assertFalse((self.root / "commands").exists())


if __name__ == "__main__":
    unittest.main()
