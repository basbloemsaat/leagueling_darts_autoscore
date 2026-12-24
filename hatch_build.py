"""Stores the latest commit in the package while it's built, for the web interface to show."""

import json
import runpy
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

PACKAGE = "src/leagueling_darts_autoscore"


class CommitHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return  # that runs from the source tree, where the commit changes without building again
        module = runpy.run_path(str(Path(self.root, PACKAGE, "_commit.py")))
        commit = module["from_git"](Path(self.root))
        if commit is None:
            return
        self._directory = tempfile.TemporaryDirectory()  # not in the source tree: it's often built as root
        path = Path(self._directory.name, module["FILE"])
        path.write_text(json.dumps(commit) + "\n")
        package = PACKAGE if self.target_name == "sdist" else Path(PACKAGE).name
        build_data["force_include"][str(path)] = f"{package}/{module['FILE']}"
