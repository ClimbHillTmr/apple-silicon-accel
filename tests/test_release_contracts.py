"""Release contract tests for CITATION.cff, CHANGELOG.md, PEP 561 py.typed, CI, pyproject.toml, and SKILL.md."""

from __future__ import annotations

import unittest
from pathlib import Path

import tomllib

import apple_silicon_accel_mcp

ROOT = Path(__file__).resolve().parents[1]


class TestReleaseContracts(unittest.TestCase):
    """Ensure release metadata, SKILL.md budget, PEP 561 typing, CHANGELOG, and CI stay synchronized."""

    def test_pyproject_package_version_and_pep561_marker(self) -> None:
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        pkg_version = pyproject["project"]["version"]
        self.assertEqual(pkg_version, apple_silicon_accel_mcp.__version__)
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

    def test_citation_cff_and_github_ci_yaml_valid(self) -> None:
        cff_path = ROOT / "CITATION.cff"
        ci_path = ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(cff_path.is_file())
        self.assertTrue(ci_path.is_file())

        try:
            import yaml  # type: ignore[import-not-found]
        except Exception:
            cff_text = cff_path.read_text(encoding="utf-8")
            self.assertIn('cff-version: "1.2.0"', cff_text)
            self.assertIn(f'version: "{apple_silicon_accel_mcp.__version__}"', cff_text)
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


if __name__ == "__main__":
    unittest.main()
