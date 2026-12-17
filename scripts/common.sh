#!/usr/bin/env bash
# =============================================================================
# common.sh  -  helpers shared by the KPlot driver scripts
# =============================================================================

# Scalar `key = value`.  A trailing inline comment (whitespace followed by # or
# ;) is stripped, so a '#' inside a path is still safe.
_cfg_get() {
  awk -v key="$1" '
    /^[[:space:]]*[#;]/ { next }
    /^[[:space:]]*\[/   { next }
    {
      k = $0; sub(/=.*/, "", k)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", k)
      if (k == key && index($0, "=")) {
        v = substr($0, index($0, "=") + 1)
        sub(/[[:space:]]+[#;].*/, "", v)
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", v)
        print v; exit
      }
    }
  ' "${CONFIG_FILE}"
}
