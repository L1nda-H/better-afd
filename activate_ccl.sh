# Switch the current shell to the CCL-Bench analysis environment.
# Usage (from the repo root):  source activate_ccl.sh
# Use the serve env (source env.sh serve) for the vLLM server and benchmark client.

_afd_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$PWD/activate_ccl.sh}")" && pwd)"
source "$_afd_here/env.sh" analysis
unset _afd_here

if [ ! -d "$CCL_BENCH_ROOT" ]; then
  echo "activate_ccl.sh: CCL-Bench checkout not found at $CCL_BENCH_ROOT (run setup.sh)" >&2
fi
echo "analysis env active; CCL_BENCH_ROOT=$CCL_BENCH_ROOT"
