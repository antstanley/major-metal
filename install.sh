#!/bin/sh
# Interactive user install for Apple Silicon. Only the final call starts work,
# so a truncated pipe cannot run part of the installation.
set -eu
umask 077

fail() {
    printf 'major-metal: %s\n' "$*" >&2
    exit 1
}

fetch() {
    curl -q -fL --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 20 "$@"
}

cleanup() {
    if [ -n "$stage" ]; then rm -f "$stage"; fi
}

# A dangling symlink or a special file must not be mistaken for a missing file.
check_file() {
    if [ -e "$1" ] || [ -L "$1" ]; then
        [ -f "$1" ] || fail "$1 is not a regular file."
    fi
}

# Stage each file next to its destination. Failed downloads leave a prior install intact.
download() {
    stage=$(mktemp "$1.XXXXXXXX")
    fetch --progress-bar -o "$stage" "$2"
    actual=$(shasum -a 256 < "$stage")
    [ "${actual%% *}" = "$3" ] || fail "SHA-256 mismatch for $1."
}

install_cli() {
    asset=major-metal-aarch64-apple-darwin
    base=https://github.com/antstanley/major-metal/releases/latest/download
    mkdir -p "$HOME/.local/bin"
    check_file "$bin"
    printf 'Installing %s\n' "$bin"
    checksum=$(fetch -sS "$base/$asset.sha256")
    download "$bin" "$base/$asset" "${checksum%% *}"
    chmod 755 "$stage"
    "$stage" --version
    mv -f "$stage" "$bin"
    stage=
}

# A relative symlink follows binary upgrades and also works in scripts.
install_shortcut() {
    shortcut=$HOME/.local/bin/mm
    if [ -L "$shortcut" ]; then
        case "$(readlink "$shortcut")" in
            major-metal|"$bin") return ;;
        esac
    fi
    if [ -e "$shortcut" ] || [ -L "$shortcut" ] || command -v mm >/dev/null 2>&1; then
        printf 'Keeping the existing mm command. Use major-metal instead.\n' >&2
        return
    fi
    ln -s major-metal "$shortcut"
    printf 'Installed mm as a shortcut for major-metal.\n'
}

# Keep existing startup files intact, including ones without a trailing newline.
add_path() {
    if [ -e "$1" ] || [ -L "$1" ]; then
        if [ ! -f "$1" ] || [ ! -r "$1" ] || [ ! -w "$1" ]; then
            printf 'Cannot update %s. Add %s to PATH manually.\n' "$1" "$HOME/.local/bin" >&2
            return
        fi
        if grep -Fqx -e "$path_line" -e "$activate" "$1"; then return; fi
    fi
    mkdir -p "${1%/*}"
    printf '\n# major-metal\n%s\n' "$path_line" >> "$1"
    printf 'Configured PATH in %s\n' "$1"
}

# A piped installer runs under sh. SHELL identifies the user's login shell.
# shellcheck disable=SC2016
configure_path() {
    activate='export PATH="$HOME/.local/bin:$PATH"'
    path_line='case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) '"$activate"' ;; esac'
    case "${SHELL:-/bin/zsh}" in
        */zsh) add_path "${ZDOTDIR:-$HOME}/.zshrc" ;;
        */bash)
            # Bash reads only the first available login file. Do not mask an existing one.
            login=$HOME/.bash_profile
            for file in "$login" "$HOME/.bash_login" "$HOME/.profile"; do
                if [ -f "$file" ]; then login=$file; break; fi
            done
            add_path "$login"
            add_path "$HOME/.bashrc"
            ;;
        */fish)
            activate='fish_add_path "$HOME/.local/bin"'
            path_line=$activate
            add_path "${XDG_CONFIG_HOME:-$HOME/.config}/fish/config.fish"
            ;;
        */sh|*/ksh) add_path "$HOME/.profile" ;;
        *) printf 'Add %s to PATH in your shell settings.\n' "$HOME/.local/bin" >&2 ;;
    esac
}

main() {
    [ "$(uname -s)/$(uname -m)" = Darwin/arm64 ] || fail "Use a native Apple Silicon terminal."
    case "${HOME:-}" in /*) ;; *) fail "An absolute HOME directory is required." ;; esac
    # Keep the CLI prompts on the terminal when stdin contains this script.
    ( : </dev/tty ) 2>/dev/null || fail "Run the installer in an interactive terminal."
    exec 3</dev/tty
    bin=$HOME/.local/bin/major-metal
    stage=
    trap cleanup EXIT
    trap 'exit 1' HUP INT TERM
    install_cli
    install_shortcut
    configure_path
    printf '\nOpen a new terminal or run this in the current one.\n'
    printf '  %s\n\n' "$activate"
    "$bin" init <&3
}

main
