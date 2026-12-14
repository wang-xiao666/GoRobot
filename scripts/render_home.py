"""Render the home pose in the same framing as the GoRobot viewer."""
from pathlib import Path
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import cv2

root = Path(__file__).resolve().parents[1]
model = mj.MjModel.from_xml_path(str(root / "models/mjcf/aviator.xml"))
data = mj.MjData(model)
mj.mj_resetDataKeyframe(model, data, model.key("aviator_home").id)
mj.mj_forward(model, data)
arms = {model.body(f"AR5-5_07{side}-W4C4A2_base").id for side in "LR"}
for body in range(1, model.nbody):
    if model.body_parentid[body] in arms:
        arms.add(body)
for g, body in enumerate(model.geom_bodyid):
    if body and body not in arms:
        model.geom_group[g] = 5
options = mj.MjvOption()
options.geomgroup[5] = 0
options.sitegroup[:] = 0
camera = mj.MjvCamera()
camera.lookat[:] = [-0.70, 0, 0]
camera.distance, camera.azimuth, camera.elevation = 1.28, 152, -25
with mj.Renderer(model, 768, 1024) as renderer:
    renderer.update_scene(data, camera, scene_option=options)
    output = root / "docs/home.png"
    if not cv2.imwrite(str(output), renderer.render()[:, :, ::-1]):
        raise RuntimeError("Failed to save render")
    print(output)
