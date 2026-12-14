#!/usr/bin/env bash
set -euo pipefail

# Persist macOS Accessibility / Microphone grants across Homebrew upgrades by signing the installed
# binary with a dedicated local Code Signing identity and fixed bundle identifier.

RAW_SIGN_IDENTITY="${ANE_DICTATE_SIGN_IDENTITY:-${ANE_DICTATE_CODESIGN_IDENTITY:-}}"
IDENTITY="${RAW_SIGN_IDENTITY:-ane-dictate Local Signer}"
CUSTOM_IDENTITY="${RAW_SIGN_IDENTITY}"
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

# Resolves an identity name or 40-hex SHA-1 hash in KEYCHAIN to a single unambiguous 40-hex SHA-1 hash.
# Deliberately without `find-identity -v`: a self-signed identity is listed as CSSMERR_TP_NOT_TRUSTED and never as
# "valid", yet codesign signs with it. Not `security ... | grep -q` either: under pipefail grep's early exit can
# SIGPIPE security and misreport a present identity.
resolve_identity_hash() {
    local want="$1"
    local listing
    listing="$(security find-identity -p codesigning "${KEYCHAIN}" 2>/dev/null)" || return 1
    python3 -c '
import re, sys

want = sys.argv[1]
line_re = re.compile(r"^\s*\d+\)\s+([0-9A-Fa-f]{40})\s+\"([^\"]+)\"(.*)$")
matches = []
for line in sys.stdin:
    m = line_re.match(line)
    if not m:
        continue
    sha1, name, rest = m.group(1).upper(), m.group(2), m.group(3)
    if want.upper() == sha1 or want == name:
        valid = "CSSMERR_" not in rest and "REVOKED" not in rest and "EXPIRED" not in rest
        matches.append((sha1, name, valid))

if not matches:
    sys.exit(1)

# Deduplicate identical hashes (security can list the same cert once per keychain search path).
unique = {}
for sha1, name, valid in matches:
    unique[sha1] = (name, valid)

if len(unique) == 1:
    print(next(iter(unique.keys())))
    sys.exit(0)

# If multiple certs share a name (e.g. one expired, one valid), pick the single valid one.
valid_only = [sha1 for sha1, (_, valid) in unique.items() if valid]
if len(valid_only) == 1:
    print(valid_only[0])
    sys.exit(0)

hashes = ", ".join(sorted(unique.keys()))
print(f"Ambiguous Code Signing identity {want!r} ({len(unique)} certificates: {hashes}). "
      "Set ANE_DICTATE_SIGN_IDENTITY to the desired 40-hex SHA-1 hash.", file=sys.stderr)
sys.exit(2)
' "${want}" <<<"${listing}"
}

first_valid_apple_dev_identity() {
    local listing
    listing="$(security find-identity -v -p codesigning "${KEYCHAIN}" 2>/dev/null)" || return 1
    python3 -c '
import re, sys
line_re = re.compile(r"^\s*\d+\)\s+([0-9A-Fa-f]{40})\s+\"Apple Development:[^\"]+\"")
for line in sys.stdin:
    m = line_re.match(line)
    if m:
        print(m.group(1).upper())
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
        --)
            shift
            if [[ $# -gt 1 ]]; then
                echo "Unexpected extra arguments: $*" >&2
                usage >&2
                exit 2
            fi
            if [[ $# -eq 1 ]]; then
                if [[ -n "${TARGET}" ]]; then
                    echo "Multiple target paths given: '${TARGET}' and '$1'" >&2
                    exit 2
                fi
                TARGET="$1"
            fi
            break
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [[ -n "${TARGET}" ]]; then
                echo "Multiple target paths given: '${TARGET}' and '$1'" >&2
                usage >&2
                exit 2
            fi
            TARGET="$1"
            shift
            ;;
    esac
done

if [[ -z "${TARGET}" ]]; then
    if command -v brew >/dev/null 2>&1; then
        if PREFIX="$(brew --prefix ane-dictate 2>/dev/null)" && [[ -n "${PREFIX}" && -f "${PREFIX}/bin/ane-dictate" && -x "${PREFIX}/bin/ane-dictate" ]]; then
            TARGET="${PREFIX}/bin/ane-dictate"
        fi
    fi
fi
if [[ -z "${TARGET}" ]] && command -v ane-dictate >/dev/null 2>&1; then
    TARGET="$(command -v ane-dictate)"
fi

if [[ "${INIT}" -eq 1 ]]; then
    rc=0
    SIGN_HASH="$(resolve_identity_hash "${IDENTITY}")" || rc=$?
    if [[ "${rc}" -eq 0 ]]; then
        echo "Identity already present in ${KEYCHAIN}: ${IDENTITY} (${SIGN_HASH})"
    elif [[ "${rc}" -eq 2 ]]; then
        exit 1
    else
        TMPDIR_CERT="$(mktemp -d)"
        chmod 700 "${TMPDIR_CERT}"
        trap 'rm -rf "${TMPDIR_CERT}"' EXIT
        (
            umask 077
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
                -config "${TMPDIR_CERT}/cert.cnf"
            PKCS12_ARGS=(-export -out "${TMPDIR_CERT}/id.p12"
                         -inkey "${TMPDIR_CERT}/key.pem" -in "${TMPDIR_CERT}/cert.pem"
                         -passout "pass:${P12_PASS}")
            # OpenSSL 3/4 requires -legacy for macOS Keychain PKCS#12 import; LibreSSL omits -legacy.
            if PKCS12_HELP="$(openssl pkcs12 -help 2>&1)" && grep -Fq -- "-legacy" <<<"${PKCS12_HELP}"; then
                PKCS12_ARGS=(-legacy "${PKCS12_ARGS[@]}")
            fi
            openssl pkcs12 "${PKCS12_ARGS[@]}"
            security import "${TMPDIR_CERT}/id.p12" -k "${KEYCHAIN}" -P "${P12_PASS}" -T /usr/bin/codesign
        )
        echo "Created local Code Signing identity: ${IDENTITY}"
    fi
elif [[ -z "${CUSTOM_IDENTITY}" ]]; then
    rc=0
    SIGN_HASH="$(resolve_identity_hash "${IDENTITY}")" || rc=$?
    if [[ "${rc}" -eq 2 ]]; then
        exit 1
    elif [[ "${rc}" -ne 0 ]]; then
        if APPLE_DEV_IDENTITY="$(first_valid_apple_dev_identity 2>/dev/null)"; then
            IDENTITY="${APPLE_DEV_IDENTITY}"
        fi
    fi
fi

rc=0
SIGN_HASH="$(resolve_identity_hash "${IDENTITY}")" || rc=$?
if [[ "${rc}" -eq 2 ]]; then
    exit 1
elif [[ "${rc}" -ne 0 ]]; then
    echo "No Code Signing identity named '${IDENTITY}' in ${KEYCHAIN}." >&2
    echo "Run '$(basename "$0") --init' once to create one, or set ANE_DICTATE_SIGN_IDENTITY." >&2
    exit 1
fi

if [[ -z "${TARGET}" || ! -e "${TARGET}" ]]; then
    echo "Target executable not found: ${TARGET:-<unset>}" >&2
    exit 1
fi

REAL_TARGET="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${TARGET}")"
if [[ ! -f "${REAL_TARGET}" || ! -x "${REAL_TARGET}" ]]; then
    echo "Target is not an executable file: ${REAL_TARGET}" >&2
    exit 1
fi

codesign --force --keychain "${KEYCHAIN}" --sign "${SIGN_HASH}" --identifier "${BUNDLE_ID}" "${REAL_TARGET}"
codesign --verify --strict "${REAL_TARGET}"

CS_INFO="$(codesign -dv --verbose=2 "${REAL_TARGET}" 2>&1)"
CS_REQ="$(codesign -d -r - "${REAL_TARGET}" 2>&1)"
if ! grep -Fq "Identifier=${BUNDLE_ID}" <<<"${CS_INFO}"; then
    echo "Verification failed: signed binary does not carry Identifier=${BUNDLE_ID}" >&2
    exit 1
fi
if grep -Fq "Signature=adhoc" <<<"${CS_INFO}" || ! grep -Fq "identifier \"${BUNDLE_ID}\"" <<<"${CS_REQ}"; then
    echo "Verification failed: signed binary lacks a persistent TCC designated requirement for '${BUNDLE_ID}'" >&2
    exit 1
fi

echo "Signed and verified ${REAL_TARGET} with '${IDENTITY}' (${SIGN_HASH}, id=${BUNDLE_ID})"
