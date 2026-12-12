"""Small compiler-backed regression tests for lint.py. Run with python3 tools/lint_cache_test.py."""
import contextlib
import io
import json
import os
import pathlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import lint


class LintCacheTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = pathlib.Path(directory.name)
        env = patch.dict(os.environ, {"HOME": directory.name})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CTCACHE_DISABLE", None)
        self.calls = []
        run = subprocess.run

        def record(line, **kwargs):
            if "--analyze" in line or "-fsyntax-only" in line:
                self.calls.append(pathlib.Path(line[-1]).name)
            return run(line, **kwargs)

        runner = patch.object(subprocess, "run", record)
        runner.start()
        self.addCleanup(runner.stop)

    def checkout(self, name):
        root = self.home / name
        build = root / "build"
        build.mkdir(parents=True)
        for key, path in (("ROOT", root), ("BUILD", build)):
            setting = patch.object(lint, key, path)
            setting.start()
            self.addCleanup(setting.stop)
        lib = root / "Source/Lib/Globals"
        lib.mkdir(parents=True)
        (lib / "shared.hpp").write_text("#pragma once\n#define VALUE 0\n")
        (lib / "middle.hpp").write_text('#include "shared.hpp"\n')
        (lib / "version.cpp").write_text('#include "middle.hpp"\nint version() {return VALUE;}\n')
        (lib / "other.cpp").write_text('#ifdef __clang_analyzer__\n#include "shared.hpp"\n#endif\n')
        (lib / "unrelated.cpp").write_text("int unrelated() {int *p = nullptr; return *p;}\n")
        database = []
        for source in lib.glob("*.cpp"):
            path = os.path.relpath(source, build)
            command = f"c++ -std=c++26 -Werror -Wpedantic -c {path}"
            database.append({"directory": str(build), "file": path, "command": command})
        (build / "compile_commands.json").write_text(json.dumps(database))
        return lib

    def test_analysis(self):
        def analyze():
            return lint.analyze_all(lint.ANALYZER_CHECKERS, lint.ANALYZER_CONFIG)

        first = self.checkout("one")
        warnings = analyze()
        self.assertIn("core.NullDereference", "".join(warnings))
        self.assertEqual(len(self.calls), 3)
        self.calls.clear()
        second = self.checkout("two")
        self.assertEqual(analyze(), [w.replace(str(first), str(second)) for w in warnings])
        self.assertEqual(self.calls, [])
        (second / "shared.hpp").write_text("#pragma once\n#define VALUE 1\n")
        analyze()
        self.assertCountEqual(self.calls, ["version.cpp", "other.cpp"])
        self.calls.clear()
        for threshold in (50, 100):
            config = (f"alpha.clone.CloneChecker:MinimumCloneComplexity={threshold}",)
            lint.analyze_all(("alpha.clone.CloneChecker",), config)
        self.assertEqual(len(self.calls), 6)
        self.calls.clear()
        with patch.dict(os.environ, {"CTCACHE_DISABLE": "1"}):
            analyze()
        self.assertEqual(len(self.calls), 3)

    def test_embedded_data(self):
        lib = self.checkout("one")
        embedded = lib / "data.bin"
        embedded.write_bytes(b"abc")
        (lib / "other.cpp").write_text('unsigned char data[] = {\n#embed "data.bin"\n};\n')
        for _ in range(2):
            lint.analyze_all(lint.ANALYZER_CHECKERS, lint.ANALYZER_CONFIG)
            self.assertEqual(lint.jumbo(), 0)
        self.assertEqual(len(self.calls), 4)
        self.calls.clear()
        embedded.write_bytes(b"def")
        lint.analyze_all(lint.ANALYZER_CHECKERS, lint.ANALYZER_CONFIG)
        self.assertEqual(lint.jumbo(), 0)
        self.assertCountEqual(self.calls, ["other.cpp", "jumbo.cpp"])

    def test_jumbo(self):
        self.checkout("one")
        self.assertEqual(lint.jumbo(), 0)
        lib = self.checkout("two")
        self.assertEqual(lint.jumbo(), 0)
        self.assertEqual(self.calls, ["jumbo.cpp"])
        (lib / "shared.hpp").write_text("#pragma once\n#define VALUE 1\n")
        self.assertEqual(lint.jumbo(), 0)
        self.assertEqual(self.calls, ["jumbo.cpp"] * 2)
        (lib / "shared.hpp").write_text("#pragma once\n#define VALUE unknown_name\n")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertNotEqual(lint.jumbo(), 0)
            self.assertNotEqual(lint.jumbo(), 0)
        self.assertEqual(self.calls, ["jumbo.cpp"] * 4)

    def test_seeds_always_run(self):
        with patch.object(lint, "analyze_all", return_value=[]), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(lint.analyze(), 0)
            (self.home / "analyzer_seeds.cpp").write_text("int harmless;\n")
            with patch.object(lint, "__file__", str(self.home / "lint.py")):
                self.assertEqual(lint.analyze(), 1)
        self.assertEqual(self.calls, ["analyzer_seeds.cpp"] * 2)


if __name__ == "__main__":
    unittest.main()
