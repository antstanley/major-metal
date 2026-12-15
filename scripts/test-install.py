"""Drive the release installer through a pipe with a separate controlling terminal."""
import errno
import os
from pathlib import Path
import pty
import select
import subprocess
import tempfile
import unittest

DIST = Path("target/dist").resolve()
ASSET = "major-metal-aarch64-apple-darwin"

# Keep real shell, checksum, file handling and binary execution. Only replace the network.
CURL = r"""#!/bin/sh
set -eu
out=/dev/stdout
while [ "$#" -gt 1 ]; do
    if [ "$1" = -o ]; then out=$2; shift; fi
    shift
done
base=https://github.com/antstanley/major-metal/releases/latest/download
case "$1" in
    "$base/$ASSET.sha256") cat "$DIST/$ASSET.sha256" ;;
    "$base/$ASSET") cp "$DIST/$ASSET" "$out"
        if [ -n "$CORRUPT" ]; then printf oops >> "$out"; fi ;;
    https://huggingface.co/*/Majorana-1-1.5bpw.gguf) printf truncated > "$out" ;;
    *) exit 2 ;;
esac
"""


def install(home, answers, corrupt=False, expect=0):
    env = dict(os.environ, HOME=str(home), DIST=str(DIST), ASSET=ASSET,
               CORRUPT="1" if corrupt else "", PATH=f"{home}:/usr/bin:/bin")
    pid, master = pty.fork()
    if pid == 0:
        os.execve("/bin/sh", ["sh", "-c", 'cat "$DIST/install.sh" | /bin/sh'], env)
    output = bytearray()
    try:
        os.write(master, answers.encode())
        while select.select([master], [], [], 30)[0]:
            try:
                chunk = os.read(master, 4096)
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
                break
            if not chunk:
                break
            output.extend(chunk)
        else:
            raise TimeoutError(output)
    finally:
        os.close(master)
        _, status = os.waitpid(pid, 0)
    if os.waitstatus_to_exitcode(status) != expect:
        raise AssertionError(output.decode())
    return output.decode()


class InstallTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="test major-metal ")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        curl = self.home / "curl"
        curl.write_text(CURL)
        curl.chmod(0o755)
        self.binary = self.home / ".local/bin/major-metal"
        self.config = self.home / ".config/major-metal/config.toml"

    def test_defaults_and_upgrade(self):
        output = install(self.home, "\n" * 6)
        self.assertIn("major-metal serve", output)
        self.assertIn('major-metal chat -m "$MODEL" -c 4096 --kv4', output)
        self.assertTrue((self.home / ".local/share/major-metal/models").is_dir())
        settings = self.config.read_text()
        self.assertIn('bind = "127.0.0.1:8080"', settings)
        self.assertIn("context = 4096\nlanes = 1\nkv4 = true", settings)
        self.assertIn("Majorana-1-1.5bpw.gguf", settings)
        self.assertEqual(self.config.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.binary.read_bytes(), (DIST / ASSET).read_bytes())
        self.config.write_text("preserve me\n")
        self.assertIn("Keeping", install(self.home, "\n"))
        self.assertEqual(self.config.read_text(), "preserve me\n")

    def test_custom_path_and_invalid_answers(self):
        path = r"""~/my "weights"\file's.gguf"""
        answers = f"n\n{path}\n0\n9090\nbad\n2048\n17\n2\nbad\nkv8\n"
        output = install(self.home, answers)
        self.assertIn("127.0.0.1:9090", output)
        self.assertIn('major-metal run -m "$MODEL" -c 2048 --kv8', output)
        settings = self.config.read_text()
        self.assertIn(r'my \"weights\"\\', settings)
        self.assertIn("context = 2048\nlanes = 2\nkv8 = true", settings)
        # Reject a remote override before loading a model. This exercises real config discovery.
        result = subprocess.run([self.binary, "serve", "--bind", "0.0.0.0:8080"],
                                cwd=self.home, env=dict(os.environ, HOME=str(self.home)),
                                capture_output=True, text=True, timeout=10)
        self.assertIn("requires --allow-remote", result.stderr)

    def test_fp16_and_limits(self):
        output = install(self.home, "n\n\n65536\n65535\n1048577\n1048576\n16\nfp16\n")
        self.assertIn('major-metal chat -m "$MODEL" -c 1048576 --effort none', output)
        settings = self.config.read_text()
        self.assertIn('bind = "127.0.0.1:65535"', settings)
        self.assertIn("context = 1048576\nlanes = 16", settings)
        self.assertNotIn("kv4 =", settings)
        self.assertNotIn("kv8 =", settings)

    def test_dangling_config_link_is_preserved(self):
        self.config.parent.mkdir(parents=True)
        self.config.symlink_to("absent.toml")
        self.assertIn("not a regular file", install(self.home, "\n" * 6, expect=1))
        self.assertTrue(self.config.is_symlink())

    def test_corrupt_binary_leaves_old_install(self):
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"original")
        self.assertIn("SHA-256 mismatch", install(self.home, "", corrupt=True, expect=1))
        self.assertEqual(list(self.binary.parent.iterdir()), [self.binary])
        self.assertEqual(self.binary.read_bytes(), b"original")

    def test_corrupt_model_is_never_installed(self):
        self.assertIn("SHA-256 mismatch", install(self.home, "y\n", expect=1))
        self.assertFalse(self.config.exists())
        self.assertFalse(list(self.home.rglob("*.gguf*")))


if __name__ == "__main__":
    unittest.main()
