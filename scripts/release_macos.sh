#!/usr/bin/env bash
set -euo pipefail

# Local macOS release checklist for ane-dictate (Homebrew 5.0-7.0+ standards).
# Verifies clean git state, version parity across manifests, tarball SHA-256,
# optional Developer ID signing + Apple notarization, and brew style / strict audit.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUNDLE_ID="${ANE_DICTATE_BUNDLE_ID:-io.github.avion23.ane-dictate}"
DEV_ID_IDENTITY="${ANE_DICTATE_DEV_ID_IDENTITY:-}"
NOTARY_PROFILE="${ANE_DICTATE_NOTARY_PROFILE:-}"
TAP_NAME="${ANE_DICTATE_HOMEBREW_TAP:-avion23/ane-dictate}"

ALLOW_DIRTY=0
FETCH_TARBALL=0
ONLINE_AUDIT=0
TARBALL_PATH=""
SIGN_BINARY=""
NOTARIZE_BINARY=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Local macOS release verification and signing checklist for ane-dictate.

Options:
  --check                  Run release checklist (default).
  --allow-dirty            Allow uncommitted changes in the git working tree.
  --tarball PATH           Verify SHA-256 of a local release tarball against Formula/ane-dictate.rb.
  --fetch-tarball          Download the tagged tarball URL from Formula/ane-dictate.rb and verify SHA-256.
  --sign BINARY            Sign BINARY with a Developer ID Application certificate (hardened runtime + timestamp).
  --notarize BINARY        Sign and submit BINARY to Apple Notary Service via xcrun notarytool --wait.
  --notary-profile NAME    Keychain profile for notarytool (default: \$ANE_DICTATE_NOTARY_PROFILE).
  --online                 Pass --online to brew audit --strict.
  --tap USER/REPO          Homebrew tap name for brew audit (default: ${TAP_NAME}).
  -h, --help               Show this help message.

Environment:
  ANE_DICTATE_DEV_ID_IDENTITY  Optional 40-hex SHA-1 or exact "Developer ID Application: ..." name.
  ANE_DICTATE_NOTARY_PROFILE   Keychain profile created with 'xcrun notarytool store-credentials'.
  ANE_DICTATE_BUNDLE_ID        Code signing identifier (default: ${BUNDLE_ID}).
  ANE_DICTATE_HOMEBREW_TAP     Tap name for brew audit (default: ${TAP_NAME}).
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

require_arg() {
    local opt="$1"
    if [[ $# -lt 2 || -z "$2" ]]; then
        die "Option ${opt} requires a value."
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            shift
            ;;
        --allow-dirty)
            ALLOW_DIRTY=1
            shift
            ;;
        --fetch-tarball)
            FETCH_TARBALL=1
            shift
            ;;
        --online)
            ONLINE_AUDIT=1
            shift
            ;;
        --tarball)
            require_arg "$@"
            TARBALL_PATH="$2"
            shift 2
            ;;
        --sign)
            require_arg "$@"
            SIGN_BINARY="$2"
            shift 2
            ;;
        --notarize)
            require_arg "$@"
            NOTARIZE_BINARY="$2"
            SIGN_BINARY="$2"
            shift 2
            ;;
        --notary-profile)
            require_arg "$@"
            NOTARY_PROFILE="$2"
            shift 2
            ;;
        --tap)
            require_arg "$@"
            TAP_NAME="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

WORK_DIR=""
cleanup() {
    if [[ -n "${WORK_DIR}" && -d "${WORK_DIR}" ]]; then
        rm -rf "${WORK_DIR}"
    fi
}
trap cleanup EXIT

# 1. Verify clean git tree unless explicitly opted out.
echo "==> [1/5] Checking git working tree"
if ! git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    die "${REPO_ROOT} is not a git repository."
fi
GIT_STATUS="$(git -C "${REPO_ROOT}" status --porcelain)"
if [[ -n "${GIT_STATUS}" ]]; then
    if [[ "${ALLOW_DIRTY}" -eq 1 ]]; then
        echo "WARN: Working tree has uncommitted changes (--allow-dirty set)."
    else
        echo "${GIT_STATUS}" >&2
        die "Git working tree is dirty. Commit/stash changes or pass --allow-dirty."
    fi
else
    echo "OK: Git working tree is clean ($(git -C "${REPO_ROOT}" rev-parse --short HEAD))."
fi

# 2. Verify version parity across CMakeLists.txt, pyproject.toml, ane_weights, and Formula/ane-dictate.rb.
echo "==> [2/5] Checking version parity across release manifests"
MANIFEST_INFO="$(python3 - "${REPO_ROOT}" <<'PY'
import re
import sys
import tomllib
from pathlib import Path

root = Path(sys.argv[1])

cmake_text = (root / "CMakeLists.txt").read_text(encoding="utf-8")
m_cmake = re.search(r"^project\(\s*ane_dictate\s+VERSION\s+(\d+\.\d+\.\d+)\b", cmake_text, re.MULTILINE)
if not m_cmake:
    sys.exit("CMakeLists.txt missing project(ane_dictate VERSION X.Y.Z ...)")

pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
v_pyproject = pyproject["project"]["version"]

init_text = (root / "python" / "ane_weights" / "__init__.py").read_text(encoding="utf-8")
m_init = re.search(r'^__version__\s*=\s*"(\d+\.\d+\.\d+)"\s*$', init_text, re.MULTILINE)
if not m_init:
    sys.exit('python/ane_weights/__init__.py missing __version__ = "X.Y.Z"')

formula_text = (root / "Formula" / "ane-dictate.rb").read_text(encoding="utf-8")
m_url = re.search(r'^\s*url\s+"(https://[^"]+/archive/refs/tags/v(\d+\.\d+\.\d+)\.tar\.gz)"\s*$', formula_text, re.MULTILINE)
if not m_url:
    sys.exit("Formula/ane-dictate.rb missing immutable tagged GitHub archive url")

m_sha = re.search(r'^\s*sha256\s+"([0-9a-f]{64})"\s*$', formula_text, re.MULTILINE)
if not m_sha:
    sys.exit("Formula/ane-dictate.rb missing valid 64-hex lowercase sha256")

versions = {
    "CMakeLists.txt": m_cmake.group(1),
    "pyproject.toml": v_pyproject,
    "python/ane_weights/__init__.py": m_init.group(1),
    "Formula/ane-dictate.rb": m_url.group(2),
}
if len(set(versions.values())) != 1:
    details = ", ".join(f"{k}={v}" for k, v in versions.items())
    sys.exit(f"Version mismatch across release manifests: {details}")

print(f"{m_cmake.group(1)}\t{m_url.group(1)}\t{m_sha.group(1)}")
PY
)"
IFS=$'\t' read -r VERSION FORMULA_URL FORMULA_SHA256 <<<"${MANIFEST_INFO}"
echo "OK: All release manifests declare v${VERSION}."

# 3. Verify or compute tarball SHA-256.
echo "==> [3/5] Checking release tarball SHA-256"
if [[ -n "${TARBALL_PATH}" && "${FETCH_TARBALL}" -eq 1 ]]; then
    die "Pass at most one of --tarball or --fetch-tarball."
fi

verify_tarball_sha256() {
    local archive_path="$1"
    if [[ ! -f "${archive_path}" ]]; then
        die "Tarball not found: ${archive_path}"
    fi
    local actual_sha
    actual_sha="$(shasum -a 256 "${archive_path}" | awk '{print $1}')"
    echo "Computed sha256: ${actual_sha}"
    echo "Formula  sha256: ${FORMULA_SHA256}"
    if [[ "${actual_sha}" != "${FORMULA_SHA256}" ]]; then
        die "Tarball SHA-256 mismatch! Update Formula/ane-dictate.rb to sha256 \"${actual_sha}\"."
    fi
    echo "OK: Tarball SHA-256 matches Formula/ane-dictate.rb."
}

if [[ -n "${TARBALL_PATH}" ]]; then
    verify_tarball_sha256 "${TARBALL_PATH}"
elif [[ "${FETCH_TARBALL}" -eq 1 ]]; then
    WORK_DIR="$(mktemp -d)"
    FETCHED_TARBALL="${WORK_DIR}/ane-dictate-v${VERSION}.tar.gz"
    echo "Fetching ${FORMULA_URL}"
    curl -fsSL --retry 3 -o "${FETCHED_TARBALL}" "${FORMULA_URL}"
    verify_tarball_sha256 "${FETCHED_TARBALL}"
else
    echo "OK: Formula/ane-dictate.rb carries valid 64-hex sha256 (${FORMULA_SHA256}) for ${FORMULA_URL}."
    echo "    Tip: run with --fetch-tarball (after pushing tag v${VERSION}) or --tarball FILE to verify bytes."
fi

# 4. Optional Developer ID signing + Apple notarization.
resolve_developer_id_hash() {
    local want="$1"
    local listing
    listing="$(security find-identity -v -p codesigning 2>/dev/null)" || return 1
    python3 - "${want}" "${listing}" <<'PY'
import re
import sys

want = sys.argv[1].strip()
listing = sys.argv[2]
line_re = re.compile(r'^\s*\d+\)\s+([0-9A-Fa-f]{40})\s+"([^"]+)"(.*)$')
unique = {}
for line in listing.splitlines():
    m = line_re.match(line)
    if not m:
        continue
    sha1, name, rest = m.group(1).upper(), m.group(2), m.group(3)
    if "CSSMERR_" in rest or "REVOKED" in rest or "EXPIRED" in rest:
        continue
    if want:
        if want.upper() == sha1 or want == name:
            unique[sha1] = name
    elif name.startswith("Developer ID Application:"):
        unique[sha1] = name

if not unique:
    sys.exit(1)
if len(unique) == 1:
    sha1, name = next(iter(unique.items()))
    print(f"{sha1}\t{name}")
    sys.exit(0)

print(
    f"Ambiguous Developer ID Application identity ({len(unique)} valid certificates found). "
    "Set ANE_DICTATE_DEV_ID_IDENTITY to the exact 40-hex SHA-1 hash or certificate name.",
    file=sys.stderr,
)
sys.exit(2)
PY
}

if [[ -n "${SIGN_BINARY}" ]]; then
    echo "==> [4/5] Developer ID signing & verification"
    if [[ ! -f "${SIGN_BINARY}" || ! -x "${SIGN_BINARY}" ]]; then
        die "Binary to sign not found or not executable: ${SIGN_BINARY}"
    fi
    REAL_BINARY="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${SIGN_BINARY}")"

    rc=0
    DEV_ID_MATCH="$(resolve_developer_id_hash "${DEV_ID_IDENTITY}")" || rc=$?
    if [[ "${rc}" -eq 2 ]]; then
        exit 1
    elif [[ "${rc}" -ne 0 ]]; then
        die "No valid 'Developer ID Application' signing identity found in keychain. Install a Developer ID Application certificate or set ANE_DICTATE_DEV_ID_IDENTITY."
    fi
    IFS=$'\t' read -r DEV_ID_HASH DEV_ID_NAME <<<"${DEV_ID_MATCH}"

    codesign --force --options runtime --timestamp \
        --sign "${DEV_ID_HASH}" \
        --identifier "${BUNDLE_ID}" \
        "${REAL_BINARY}"
    codesign --verify --deep --strict --verbose=2 "${REAL_BINARY}"

    CS_INFO="$(codesign -dv --verbose=2 "${REAL_BINARY}" 2>&1)"
    if ! grep -Fq "Identifier=${BUNDLE_ID}" <<<"${CS_INFO}"; then
        die "Signed binary missing Identifier=${BUNDLE_ID}."
    fi
    if ! grep -Eq "flags=.*runtime" <<<"${CS_INFO}"; then
        die "Signed binary does not have Hardened Runtime enabled."
    fi
    echo "OK: Signed ${REAL_BINARY} with '${DEV_ID_NAME}' (Hardened Runtime + timestamp, id=${BUNDLE_ID})."

    if [[ -n "${NOTARIZE_BINARY}" ]]; then
        echo "==> [4b/5] Submitting to Apple Notary Service"
        if [[ -z "${NOTARY_PROFILE}" ]]; then
            die "Notarization requested but no keychain profile configured. Set ANE_DICTATE_NOTARY_PROFILE or pass --notary-profile NAME (created via 'xcrun notarytool store-credentials')."
        fi
        if ! xcrun --find notarytool >/dev/null 2>&1; then
            die "xcrun notarytool not found. Install Xcode or Command Line Tools."
        fi
        if [[ -z "${WORK_DIR}" ]]; then
            WORK_DIR="$(mktemp -d)"
        fi
        NOTARY_ZIP="${WORK_DIR}/$(basename "${REAL_BINARY}").zip"
        ditto -c -k --keepParent "${REAL_BINARY}" "${NOTARY_ZIP}"
        NOTARY_JSON="$(xcrun notarytool submit "${NOTARY_ZIP}" --keychain-profile "${NOTARY_PROFILE}" --wait --output-format json)"
        python3 - "${NOTARY_JSON}" <<'PY'
import json
import sys

payload = json.loads(sys.argv[1])
status = payload.get("status", "")
submission_id = payload.get("id", "<unknown>")
if status != "Accepted":
    sys.exit(f"Notarization failed (id={submission_id}, status={status!r}). Run: xcrun notarytool log {submission_id} --keychain-profile <profile>")
print(f"OK: Apple notarization Accepted (submission id={submission_id}).")
PY
    fi
else
    echo "==> [4/5] Skipping Developer ID signing & notarization (pass --sign or --notarize to enable)"
fi

# 5. Homebrew style & strict audit.
echo "==> [5/5] Running brew style and brew audit --strict"
if ! command -v brew >/dev/null 2>&1; then
    die "Homebrew ('brew') not found in PATH."
fi

FORMULA_FILE="${REPO_ROOT}/Formula/ane-dictate.rb"
brew style "${FORMULA_FILE}"

TAP_LIST="$(brew tap)"
if ! grep -Fxq "${TAP_NAME}" <<<"${TAP_LIST}"; then
    die "Homebrew tap '${TAP_NAME}' is not tapped locally (Homebrew 7.0 disables path-based 'brew audit'). Run: brew tap ${TAP_NAME} \"${REPO_ROOT}\" && brew trust --formula ${TAP_NAME}/ane-dictate"
fi
TAP_REPO="$(brew --repository "${TAP_NAME}")"
TAP_FORMULA="${TAP_REPO}/Formula/ane-dictate.rb"
if [[ ! -f "${TAP_FORMULA}" ]] || ! cmp -s "${FORMULA_FILE}" "${TAP_FORMULA}"; then
    die "Installed tap formula (${TAP_FORMULA}) differs from ${FORMULA_FILE}. Sync the tap checkout before running 'brew audit --strict --formula ${TAP_NAME}/ane-dictate'."
fi

AUDIT_ARGS=(--strict --formula)
if [[ "${ONLINE_AUDIT}" -eq 1 ]]; then
    AUDIT_ARGS+=(--online)
fi
brew audit "${AUDIT_ARGS[@]}" "${TAP_NAME}/ane-dictate"
echo "OK: brew style and brew audit --strict passed for ${TAP_NAME}/ane-dictate."
