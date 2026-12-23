"""Release contract tests for CITATION.cff, CHANGELOG.md, PEP 561 py.typed, CI/Release workflows, pyproject.toml, and SKILL.md."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10 compatibility (PEP 680 landed in 3.11)
    import tomli as tomllib  # type: ignore[import-not-found]

import apple_silicon_accel_mcp

ROOT = Path(__file__).resolve().parents[1]


class TestReleaseContracts(unittest.TestCase):
    """Ensure release metadata, SKILL.md budget, PEP 561 typing, CHANGELOG, CI, and PyPI OIDC workflow stay synchronized."""

    def test_pyproject_package_version_spdx_license_and_pep561_marker(self) -> None:
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        pkg_version = pyproject["project"]["version"]
        self.assertEqual(pkg_version, apple_silicon_accel_mcp.__version__)
        # PEP 639 SPDX license expression (no legacy TOML table or deprecated classifier)
        self.assertEqual(pyproject["project"]["license"], "MIT")
        self.assertIn("LICENSE", pyproject["project"].get("license-files", []))
        for clf in pyproject["project"].get("classifiers", []):
            self.assertFalse(clf.startswith("License ::"), f"Deprecated PEP 639 license classifier: {clf}")

        # Python 3.10 CI compatibility contract (`tomllib` is Python 3.11+ only)
        dev_deps = pyproject["project"]["optional-dependencies"]["dev"]
        self.assertTrue(
            any("tomli" in dep and "3.11" in dep for dep in dev_deps),
            "dev dependencies must include tomli marker for Python < 3.11",
        )
        for test_file in (ROOT / "tests").glob("test_*.py"):
            src = test_file.read_text(encoding="utf-8")
            self.assertIsNone(
                re.search(r"^import\s+tomllib\b", src, flags=re.MULTILINE),
                f"{test_file.name} has unguarded top-level `import tomllib` breaking Python 3.10",
            )

        self.assertTrue(
            (ROOT / "src" / "apple_silicon_accel_mcp" / "py.typed").is_file(),
            "Missing PEP 561 py.typed marker",
        )
        changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn(f"## [{pkg_version}]", changelog)

    def test_skill_md_budget_and_references_exist(self) -> None:
        skill_dir = ROOT / "skills" / "apple-silicon-accel"
        skill_md = skill_dir / "SKILL.md"
        self.assertTrue(skill_md.is_file())
        text = skill_md.read_text(encoding="utf-8")
        lines = text.splitlines()
        self.assertLess(len(lines), 500, "SKILL.md must stay under 500 lines")
        self.assertTrue(text.startswith("---\n"))
        self.assertIn("\nname: apple-silicon-accel\n", text)

        for ref_name in (
            "pytorch-mps-traps.md",
            "mlx-compile-and-metal.md",
            "coreml-ane-dispatch.md",
            "m4-vs-m5-roofline.md",
        ):
            self.assertTrue((skill_dir / "references" / ref_name).is_file(), f"Missing {ref_name}")

    def test_workflow_guardrails_against_retired_runners_and_uv_exit_code_2_traps(self) -> None:
        for rel_file in (".github/workflows/ci.yml", ".github/workflows/release.yml"):
            text = (ROOT / rel_file).read_text(encoding="utf-8")
            # 1. Retired GitHub macOS 14 runner (retired 2026-11-02)
            self.assertNotIn("macos-14", text, f"{rel_file} still references retired macos-14 runner")
            # 2. PEP 668 EXTERNALLY-MANAGED exit-code-2 failure on uv-managed Python
            self.assertNotIn("--system", text, f"{rel_file} must not pass --system to uv pip install")
            # 3. Bare `uv venv` without `--clear` collides with pre-existing .venv (exit code 2)
            bare_uv_venv = re.findall(r"^\s*uv\s+venv(?!\s+--clear)\b", text, flags=re.MULTILINE)
            self.assertEqual(bare_uv_venv, [], f"{rel_file} contains bare `uv venv` without `--clear`")
            # 4. Deprecated Node 20 action majors
            for old_action in (
                "actions/checkout@v4",
                "astral-sh/setup-uv@v5",
                "actions/upload-artifact@v4",
                "actions/download-artifact@v4",
            ):
                self.assertNotIn(old_action, text, f"{rel_file} still uses Node 20 action {old_action}")

    def test_citation_cff_ci_and_oidc_release_workflows_valid(self) -> None:
        cff_path = ROOT / "CITATION.cff"
        ci_path = ROOT / ".github" / "workflows" / "ci.yml"
        rel_path = ROOT / ".github" / "workflows" / "release.yml"
        self.assertTrue(cff_path.is_file())
        self.assertTrue(ci_path.is_file())
        self.assertTrue(rel_path.is_file())

        try:
            import yaml  # type: ignore[import-not-found]
        except Exception:
            cff_text = cff_path.read_text(encoding="utf-8")
            self.assertIn('cff-version: "1.2.0"', cff_text)
            self.assertIn(f'version: "{apple_silicon_accel_mcp.__version__}"', cff_text)
            rel_text = rel_path.read_text(encoding="utf-8")
            self.assertIn("id-token: write", rel_text)
            self.assertIn("pypa/gh-action-pypi-publish@release/v1", rel_text)
            return

        cff = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
        self.assertEqual(cff["cff-version"], "1.2.0")
        self.assertEqual(cff["version"], apple_silicon_accel_mcp.__version__)
        self.assertEqual(cff["license"], "MIT")
        self.assertGreaterEqual(len(cff.get("authors", [])), 1)

        ci = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
        self.assertIn("jobs", ci)
        for job_key in (
            "lint-and-contracts",
            "test-matrix",
            "apple-silicon-backends",
            "package-build",
        ):
            self.assertIn(job_key, ci["jobs"])
        self.assertIn("macos-15", ci["jobs"]["test-matrix"]["strategy"]["matrix"]["os"])
        self.assertEqual(ci["jobs"]["apple-silicon-backends"]["runs-on"], "macos-15")

        rel = yaml.safe_load(rel_path.read_text(encoding="utf-8"))
        # Note: PyYAML 1.1 loads bare `on:` key as boolean True
        triggers = rel.get("on") or rel.get(True) or {}
        self.assertIn("push", triggers)
        self.assertIn("v*", triggers["push"]["tags"])
        self.assertIn("release", triggers)
        self.assertIn("published", triggers["release"]["types"])
        self.assertIn("workflow_dispatch", triggers)

        rel_jobs = rel["jobs"]
        self.assertIn("build-and-verify", rel_jobs)
        self.assertIn("attach-github-release", rel_jobs)
        self.assertIn("publish-pypi", rel_jobs)

        # Build job must remain least-privilege (no id-token: write in untrusted build step)
        build_perms = rel_jobs["build-and-verify"].get("permissions", {})
        self.assertEqual(build_perms.get("contents"), "read")
        self.assertNotIn("id-token", build_perms)

        # Publish job must isolate PyPI OIDC environment and id-token: write
        pub_job = rel_jobs["publish-pypi"]
        self.assertEqual(pub_job.get("environment"), "pypi")
        self.assertEqual(pub_job["permissions"].get("id-token"), "write")
        uses_list = [s.get("uses", "") for s in pub_job.get("steps", [])]
        self.assertTrue(
            any("pypa/gh-action-pypi-publish@" in u for u in uses_list),
            "Missing pypa/gh-action-pypi-publish step",
        )


if __name__ == "__main__":
    unittest.main()
