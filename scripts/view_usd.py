"""Open a USD/USDZ file in the full Isaac Sim GUI.

Usage:
    OMNI_KIT_ACCEPT_EULA=YES env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= \
        ~/.local/bin/uv run python scripts/view_usd.py ~/Downloads/scene.usdz

Close the window or press Ctrl+C in the terminal to quit.
"""

import argparse
import os

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("path", help="USD, USDA, USDC or USDZ file to open.")
parser.add_argument(
    "--splat-parts",
    type=int,
    default=None,
    help="Keep only the first N Gaussian-splat prims active (0 hides all splats). Large scans render too slowly to"
    " navigate otherwise.",
)
args = parser.parse_args()
path = os.path.abspath(os.path.expanduser(args.path))
if not os.path.isfile(path):
    parser.error(f"File not found: {path}")

# Kit must start before anything imports pxr.
from isaacsim import SimulationApp  # noqa: E402

experience = os.path.join(os.path.dirname(__import__("isaacsim").__file__), "apps", "isaacsim.exp.full.kit")
app = SimulationApp({"headless": False}, experience=experience)

import omni.usd  # noqa: E402

print(f"[INFO] Opening {path}", flush=True)
context = omni.usd.get_context()
if args.splat_parts is None:
    context.open_stage(path)
else:
    # Deactivate the extra splat prims before the first frame, so the renderer never uploads them.
    from pxr import Usd, UsdUtils

    stage = Usd.Stage.Open(path)
    # The packaged file is read-only; keep the edits in the in-memory session layer.
    stage.SetEditTarget(stage.GetSessionLayer())
    splats = [prim for prim in stage.TraverseAll() if prim.GetTypeName().startswith("ParticleField")]
    for prim in splats[args.splat_parts :]:
        prim.SetActive(False)
    print(f"[INFO] Gaussian splat prims: keeping {min(args.splat_parts, len(splats))} of {len(splats)}", flush=True)
    context.attach_stage_with_callback(UsdUtils.StageCache.Get().Insert(stage).ToLongInt())
# Large files keep loading for a while after open_stage returns.
while omni.usd.get_context().get_stage_loading_status()[2] > 0:
    app.update()
print("[INFO] Stage loaded. Close the window to quit.", flush=True)

while app.is_running():
    app.update()
app.close()
