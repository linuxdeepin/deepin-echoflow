#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Hualet Wang
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run a test on a private session bus and forward its output to CTest."""

import subprocess
import sys
import tempfile


def main():
    # Some session bus processes retain stdout after dbus-run-session exits.
    # A regular file lets CTest collect the completed test without waiting for EOF.
    with tempfile.TemporaryFile() as output:
        result = subprocess.run(
            ["dbus-run-session", "--", *sys.argv[1:]],
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
        )
        output.seek(0)
        sys.stdout.buffer.write(output.read())
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
