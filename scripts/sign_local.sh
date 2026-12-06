#!/usr/bin/env bash
set -euo pipefail

# Persist macOS Accessibility / Microphone grants across Homebrew upgrades by signing the installed
# binary with a dedicated local Code Signing identity and fixed bundle identifier.

IDENTITY="${ANE_DICTATE_SIGN_IDENTITY:-ane-dictate Local Signer}"
CUSTOM_IDENTITY="${ANE_DICTATE_SIGN_IDENTITY:-}"
BUNDLE_ID="${ANE_DICTATE_BUNDLE_ID:-io.github.avion23.ane-dictate}"
KEYCHAIN="${ANE_DICTATE_KEYCHAIN:-${HOME}/Library/Keychains/login.keychain-db}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [--init] [BINARY_PATH]

Without --init: signs BINARY_PATH (default: \$(brew --prefix)/opt/ane-dictate/bin/ane-dictate) using either
ANE_DICTATE_SIGN_IDENTITY, the local Code Signing identity "${IDENTITY}", or the first valid
"Apple Development: ..." identity in "${KEYCHAIN}".

With --init: generates a self-signed Code Signing certificate "${IDENTITY}" into
"${KEYCHAIN}" (trust settings are left untouched) and signs BINARY_PATH.

Re-run without --init after every 'brew upgrade ane-dictate', then 'brew services restart ane-dictate'.
EOF
}

# Deliberately without `find-identity -v`: a self-signed identity is listed as CSSMERR_TP_NOT_TRUSTED and never as
# "valid", yet codesign signs with it. Not `security ... | grep -q` either: under pipefail grep's early exit can
# SIGPIPE security and misreport a present identity.
has_identity() {
    local listing
    listing="$(security find-identity -p codesigning "${KEYCHAIN}" 2>/dev/null)" || return 1
    grep -Fq "\"${1}\"" <<<"${listing}"
}

first_valid_apple_dev_identity() {
    local listing
    listing="$(security find-identity -v -p codesigning "${KEYCHAIN}" 2>/dev/null)" || return 1
    python3 -c '
import re, sys
for line in sys.stdin:
    m = re.search(r"\"(Apple Development:[^\"]+)\"", line)
    if m:
        print(m.group(1))
        sys.exit(0)
sys.exit(1)
' <<<"${listing}"
}

INIT=0
TARGET=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --init)
            INIT=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            TARGET="$1"
            shift
            ;;
    esac
done

if [[ -z "${TARGET}" ]]; then
    if command -v brew >/dev/null 2>&1; then
        PREFIX="$(brew --prefix ane-dictate 2>/dev/null || true)"
        if [[ -n "${PREFIX}" && -x "${PREFIX}/bin/ane-dictate" ]]; then
            TARGET="${PREFIX}/bin/ane-dictate"
        fi
    fi
fi
if [[ -z "${TARGET}" ]] && command -v ane-dictate >/dev/null 2>&1; then
    TARGET="$(command -v ane-dictate)"
fi

if [[ "${INIT}" -eq 1 ]]; then
    if has_identity "${IDENTITY}"; then
        echo "Identity already present in ${KEYCHAIN}: ${IDENTITY}"
    else
        TMPDIR_CERT="$(mktemp -d)"
        trap 'rm -rf "${TMPDIR_CERT}"' EXIT
        cat > "${TMPDIR_CERT}/cert.cnf" <<CFG
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = ${IDENTITY}
[ext]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
CFG
        P12_PASS="$(openssl rand -hex 16)"
        openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
            -keyout "${TMPDIR_CERT}/key.pem" -out "${TMPDIR_CERT}/cert.pem" \
            -config "${TMPDIR_CERT}/cert.cnf" 2>/dev/null
        openssl pkcs12 -export -legacy -out "${TMPDIR_CERT}/id.p12" \
            -inkey "${TMPDIR_CERT}/key.pem" -in "${TMPDIR_CERT}/cert.pem" \
            -passout "pass:${P12_PASS}" 2>/dev/null || \
        openssl pkcs12 -export -out "${TMPDIR_CERT}/id.p12" \
            -inkey "${TMPDIR_CERT}/key.pem" -in "${TMPDIR_CERT}/cert.pem" \
            -passout "pass:${P12_PASS}"
        security import "${TMPDIR_CERT}/id.p12" -k "${KEYCHAIN}" -P "${P12_PASS}" -T /usr/bin/codesign
        echo "Created local Code Signing identity: ${IDENTITY}"
    fi
elif [[ -z "${CUSTOM_IDENTITY}" ]] && ! has_identity "${IDENTITY}"; then
    if APPLE_DEV_IDENTITY="$(first_valid_apple_dev_identity 2>/dev/null)"; then
        IDENTITY="${APPLE_DEV_IDENTITY}"
    fi
fi

if ! has_identity "${IDENTITY}"; then
    echo "No Code Signing identity named '${IDENTITY}' in ${KEYCHAIN}." >&2
    echo "Run '$(basename "$0") --init' once to create one, or set ANE_DICTATE_SIGN_IDENTITY." >&2
    exit 1
fi

if [[ -z "${TARGET}" || ! -x "${TARGET}" ]]; then
    echo "Target executable not found: ${TARGET:-<unset>}" >&2
    exit 1
fi

REAL_TARGET="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${TARGET}")"
codesign --force --keychain "${KEYCHAIN}" --sign "${IDENTITY}" --identifier "${BUNDLE_ID}" "${REAL_TARGET}"
echo "Signed ${REAL_TARGET} with '${IDENTITY}' (id=${BUNDLE_ID})"
