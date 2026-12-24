# Source this file from bash for the JEV-Star simulation tools.
export SC2_JEV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export SC2PATH="$SC2_JEV_ROOT/StarCraftII"
export PATH="$SC2_JEV_ROOT/cli/bin:$PATH"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
