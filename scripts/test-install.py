"""Drive the release installer through a pipe with a separate controlling terminal."""
import errno
import os
from pathlib import Path
import pty
import re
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
    https://huggingface.co/*.gguf|https://huggingface.co/*/tokenizer.json|\
    https://huggingface.co/*.weights)
        printf '%s' "$1" > "$HOME/model-url"
        printf truncated > "$out" ;;
    *) exit 2 ;;
esac
"""


def install(home, answers, corrupt=False, expect=0, shell="/bin/zsh", **settings):
    env = dict(os.environ, HOME=str(home), DIST=str(DIST), ASSET=ASSET,
               CORRUPT="1" if corrupt else "", PATH=f"{home}:/usr/bin:/bin")
    env.update(SHELL=shell, ZDOTDIR=str(home), XDG_CONFIG_HOME=str(home / ".config"))
    env.update(settings)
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
        for name in ["Majorana-1S", "Majorana-1 (1.716", "Inkling 2 Mini", "Est. VRAM",
                     "5.01 GB", "5.71 GB", "17.48 GB", "4.87 GB", "4.89 GiB", "5.54 GiB",
                     "16.50 GiB", "Neutrino-2", "4.73 GiB"]:
            self.assertIn(name, output)
        self.assertFalse((self.home / "model-url").exists())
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

    def check_commands(self, shell, **settings):
        env = dict(HOME=str(self.home), SHELL=shell, PATH="/usr/bin:/bin", **settings)
        result = subprocess.run(
            [shell, "-ic", 'command -v mm && mm --version && major-metal --version'],
            cwd=self.home, env=env, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, check=True, timeout=10)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], str(self.binary.with_name("mm")))
        self.assertEqual(lines[1], lines[2])
        self.assertTrue(lines[1].startswith("major-metal "))

    def test_zsh_shortcut_and_path_survive_upgrade(self):
        dotdir = self.home / "shell settings"
        dotdir.mkdir()
        profile = dotdir / ".zshrc"
        profile.write_text("# keep this")
        install(self.home, "\n" * 6, ZDOTDIR=str(dotdir))
        shortcut = self.binary.with_name("mm")
        self.assertEqual(os.readlink(shortcut), "major-metal")
        original = profile.read_text()
        self.assertTrue(original.startswith("# keep this\n"))
        install(self.home, "\n", ZDOTDIR=str(dotdir))
        self.assertEqual(profile.read_text(), original)
        self.check_commands("/bin/zsh", ZDOTDIR=str(dotdir))

    def test_bash_preserves_existing_login_profile(self):
        profile = self.home / ".profile"
        profile.write_text("# keep this\n")
        install(self.home, "\n" * 6, shell="/bin/bash")
        self.assertFalse((self.home / ".bash_profile").exists())
        self.assertIn(".local/bin", profile.read_text())
        self.check_commands("/bin/bash")
        path = subprocess.check_output(
            ["/bin/bash", "-c", '. "$HOME/.profile"; . "$HOME/.bashrc"; echo "$PATH"'],
            env=dict(HOME=str(self.home), PATH="/bin:/usr/bin"), text=True)
        self.assertEqual(path.strip().split(":").count(str(self.binary.parent)), 1)

    def test_existing_shortcut_is_preserved(self):
        shortcut = self.binary.with_name("mm")
        shortcut.parent.mkdir(parents=True)
        shortcut.symlink_to("other-command")
        output = install(self.home, "\n" * 6)
        self.assertIn("Keeping the existing mm", output)
        self.assertEqual(os.readlink(shortcut), "other-command")
        self.assertTrue(self.binary.is_file())

    def test_existing_mm_elsewhere_on_path_is_not_shadowed(self):
        other = self.home / "mm"
        other.write_text("#!/bin/sh\nexit 1\n")
        other.chmod(0o755)
        output = install(self.home, "\n" * 6)
        self.assertIn("Keeping the existing mm", output)
        self.assertFalse(self.binary.with_name("mm").exists())

    def test_fish_uses_its_own_startup_file(self):
        output = install(self.home, "\n" * 6, shell="/opt/homebrew/bin/fish")
        self.assertIn("set MODEL '", output)
        install(self.home, "\n", shell="/opt/homebrew/bin/fish")
        profile = self.home / ".config/fish/config.fish"
        self.assertEqual(profile.read_text().count('fish_add_path "$HOME/.local/bin"'), 1)
        self.assertFalse((self.home / ".zshrc").exists())

    def test_existing_path_export_is_preserved(self):
        profile = self.home / ".zshrc"
        original = 'export PATH="$HOME/.local/bin:$PATH"\n'
        profile.write_text(original)
        install(self.home, "\n" * 6)
        self.assertEqual(profile.read_text(), original)
        self.check_commands("/bin/zsh")

    def test_custom_path_and_invalid_answers(self):
        path = r"""~/my "weights"\file's.gguf"""
        answers = f"0\n9090\nbad\n2048\n17\n2\nbad\nkv8\n5\n{path}\n"
        output = install(self.home, answers)
        self.assertIn("127.0.0.1:9090", output)
        self.assertIn('major-metal run -m "$MODEL" -c 2048 --kv8', output)
        settings = self.config.read_text()
        self.assertIn("file's.gguf", settings)
        self.assertIn("context = 2048\nlanes = 2\nkv8 = true", settings)
        # Reject a remote override before loading a model. This exercises real config discovery.
        result = subprocess.run([self.binary, "serve", "--bind", "0.0.0.0:8080"],
                                cwd=self.home, env=dict(os.environ, HOME=str(self.home)),
                                capture_output=True, text=True, timeout=10)
        self.assertIn("requires --allow-remote", result.stderr)

    def test_fp16_and_limits(self):
        output = install(self.home, "65536\n65535\n1048577\n1048576\n16\nfp16\n5\n\n")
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
        self.assertFalse((self.home / ".zshrc").exists())

    def test_corrupt_models_never_replace_config(self):
        self.config.parent.mkdir(parents=True)
        self.config.write_text("preserve me")
        names = ["Majorana-1-1.5bpw.gguf", "Majorana-1.gguf", "Inkling-2-Mini-Q4_K_M.gguf",
                 "tokenizer.json"]
        for choice, name in enumerate(names, 1):
            with self.subTest(name=name):
                answers = "y\n" + "\n" * 4 + f"{choice}\ny\ny\n"
                output = install(self.home, answers, expect=1)
                self.assertIn("SHA-256 mismatch", output)
                url = (self.home / "model-url").read_text()
                self.assertRegex(url, r"/resolve/[a-f0-9]{40}/")
                self.assertTrue(url.endswith("/" + name))
                self.assertEqual(self.config.read_text(), "preserve me")
                self.assertFalse(list((self.home / ".local/share/major-metal/models").iterdir()))

    def test_neutrino_needs_an_accepted_license(self):
        # The menu tells whether this machine also asks the over-budget question.
        menu = install(self.home, "\n" * 6)
        budget = "y\n" if re.search(r"Neutrino-2 .*Over budget", menu) else ""
        self.config.unlink()
        # Decline the license, then choose the default local file.
        output = install(self.home, "\n" * 4 + "4\n" + budget + "\n" * 3)
        self.assertIn("Fermion Community License 1.1", output)
        self.assertRegex(output, r"FermionResearch/Neutrino-2/blob/[a-f0-9]{40}/LICENSE.md")
        self.assertFalse((self.home / "model-url").exists())
        self.assertFalse((self.home / ".local/share/major-metal/models/Neutrino-2").exists())
        self.assertNotRegex(output, r"Neutrino-2 .*Recommended")

    def test_cancelled_init_preserves_config(self):
        self.config.parent.mkdir(parents=True)
        self.config.write_text("original")
        result = subprocess.run(
            [DIST / ASSET, "init"], cwd=self.home, env=dict(os.environ, HOME=str(self.home)),
            input="y\n9090\n", text=True, capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.config.read_text(), "original")

    def test_standalone_init_recalculates_and_writes_separate_config(self):
        install(self.home, "\n" * 6)
        original = self.config.read_bytes()
        shortcut = self.binary.with_name("mm")
        result = subprocess.run(
            [shortcut, "init", "--config", "work.toml"], cwd=self.home,
            env=dict(os.environ, HOME=str(self.home), PATH=f"{self.home}:/usr/bin:/bin"),
            input="\n\n\n\n6\n9090\n8192\n2\nkv8\n5\nother.gguf\n", text=True,
            capture_output=True, check=True, timeout=15)
        self.assertEqual(result.stdout.count("Est. VRAM"), 2)
        updated = (self.home / "work.toml").read_text()
        self.assertIn(str(self.home / "other.gguf"), updated)
        self.assertIn("context = 8192\nlanes = 2\nkv8 = true", updated)
        self.assertEqual(self.config.read_bytes(), original)

    def test_packaged_blake3_sidecar_exists_and_matches_format(self):
        sidecar = (DIST / f"{ASSET}.blake3").read_text()
        self.assertRegex(sidecar, rf"\A[0-9a-f]{{64}}  {ASSET}\n\Z")

if __name__ == "__main__":
    unittest.main()
