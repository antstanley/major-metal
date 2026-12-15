#!/bin/sh
# Interactive user install for Apple Silicon. Only the final call starts work,
# so a truncated pipe cannot run part of the installation.
set -eu
umask 077

fail() {
    printf 'major-metal: %s\n' "$*" >&2
    exit 1
}

ask() {
    printf '%s ' "$1" >&2
    IFS= read -r reply <&3 || fail "Input cancelled."
}

confirm() {
    while :; do
        ask "$1 [y/N]"
        case "$reply" in
            [Yy]|[Yy][Ee][Ss]) return 0 ;;
            ''|[Nn]|[Nn][Oo]) return 1 ;;
        esac
    done
}

number() {
    while :; do
        ask "$1 [$2]"
        reply=${reply:-$2}
        case "$reply" in
            0*|*[!0-9]*|????????*) ;;
            *) if [ "$reply" -le "$3" ]; then return; fi ;;
        esac
        printf 'Enter a whole number from 1 through %s.\n' "$3" >&2
    done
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
    set_model='MODEL='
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
            set_model='set MODEL '
            add_path "${XDG_CONFIG_HOME:-$HOME/.config}/fish/config.fish"
            ;;
        */sh|*/ksh) add_path "$HOME/.profile" ;;
        *) printf 'Add %s to PATH in your shell settings.\n' "$HOME/.local/bin" >&2 ;;
    esac
}

choose_model() {
    models=$HOME/.local/share/major-metal/models
    model=$models/Majorana-1-1.5bpw.gguf
    revision=02b7b792000daff55d82dafaa359967c0b7a7050
    digest=cebef535f7b0c284e60382f1a06ff428f14b07737a0039826460eb1f505dd4d9
    url=https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/resolve/$revision
    if [ ! -f "$model" ] && confirm "Download Majorana-1S from Hugging Face (5.01 GB)?"; then
        mkdir -p "$models"
        check_file "$model"
        download "$model" "$url/Majorana-1-1.5bpw.gguf" "$digest"
        mv "$stage" "$model"
        stage=
        return
    fi
    ask "GGUF path, or press Enter to use $model"
    case "$reply" in
        '') mkdir -p "$models" ;;
        /*) model=$reply ;;
        \~/*) model=$HOME/${reply#\~/} ;;
        *) model=$PWD/$reply ;;
    esac
    check_file "$model"
    if [ ! -f "$model" ]; then
        printf 'Before running inference, place a GGUF at %s or edit the model path.\n' "$model"
    fi
}

configure() {
    check_file "$config"
    if [ -f "$config" ] && ! confirm "Replace the existing $config?"; then
        printf 'Keeping %s\n' "$config"
        return
    fi
    choose_model
    case "$model" in *[[:cntrl:]]*) fail "Invalid character in the model path." ;; esac
    number "Local HTTP port on 127.0.0.1" 8080 65535
    port=$reply
    number "Context size in tokens" 4096 1048576
    context=$reply
    number "Concurrent lanes" 1 16
    lanes=$reply
    while :; do
        ask "KV cache format (kv4, kv8, fp16) [kv4]"
        case "$reply" in
            ''|kv4|KV4) cache=kv4; break ;;
            kv8|KV8) cache=kv8; break ;;
            fp16|FP16) cache=fp16; break ;;
        esac
    done
    mkdir -p "$HOME/.config/major-metal"
    stage=$(mktemp "$config.XXXXXXXX")
    escaped=$(printf '%s\n' "$model" | sed 's/[\\"]/\\&/g')
    {
        printf 'model = "%s"\n' "$escaped"
        printf 'bind = "127.0.0.1:%s"\n' "$port"
        printf 'context = %s\nlanes = %s\n' "$context" "$lanes"
        if [ "$cache" != fp16 ]; then printf '%s = true\n' "$cache"; fi
    } > "$stage"
    mv -f "$stage" "$config"
    stage=
    printf 'Saved %s\n' "$config"
}

# The examples must expand variables in the caller's shell.
# shellcheck disable=SC2016
instructions() {
    printf '\nOpen a new terminal or run this in the current one.\n'
    printf '  %s\n' "$activate"
    printf '\nStart the server with your settings\n'
    printf '%s\n' '  major-metal serve --config "$HOME/.config/major-metal/config.toml"'
    if [ -n "$port" ]; then printf '  # http://127.0.0.1:%s\n' "$port"; fi
    printf '\nOr use the CLI directly\n'
    if [ -n "$model" ]; then
        options="-c $context"
        if [ "$cache" != fp16 ]; then options="$options --$cache"; fi
        quoted=$(printf '%s\n' "$model" | sed "s/'/'\\\\''/g")
    else
        options=--kv4
        quoted=/path/to/your/model.gguf
    fi
    printf "  %s'%s'\n" "$set_model" "$quoted"
    printf '  major-metal run -m "$MODEL" %s --greedy -p "Hello" -n 16\n' "$options"
    printf '  major-metal chat -m "$MODEL" %s --effort none\n' "$options"
    printf '  major-metal --help\n'
}

main() {
    [ "$(uname -s)/$(uname -m)" = Darwin/arm64 ] || fail "Use a native Apple Silicon terminal."
    case "${HOME:-}" in /*) ;; *) fail "An absolute HOME directory is required." ;; esac
    # stdin contains this script in a curl pipeline. Read all answers from the terminal.
    ( : </dev/tty ) 2>/dev/null || fail "Run the installer in an interactive terminal."
    exec 3</dev/tty
    bin=$HOME/.local/bin/major-metal
    config=$HOME/.config/major-metal/config.toml
    model=
    port=
    stage=
    trap cleanup EXIT
    trap 'exit 1' HUP INT TERM
    install_cli
    install_shortcut
    configure_path
    configure
    instructions
}

main
