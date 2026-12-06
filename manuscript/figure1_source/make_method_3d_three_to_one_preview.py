"""Full-width 1:3 method figure: slim vertical loop, large 3D scene.

The scene uses the candidate rollout and execution transition of validation_r9.
The author-designed scene is illustrative, not an evaluation seed or result.
"""

import hashlib
import json
import sys
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[4]
R9_SNAPSHOT = PROJECT_ROOT / "11_validation" / "r9_primary_2026-09-28" / "snapshot" / "crescent"
sys.path.insert(0, str(R9_SNAPSHOT))
from validation_r9.engine import GeofencePlanner, outside_workspace

OUT = HERE / "previews"
PANEL_PDF = OUT / "fig1_three_to_one_3d_panel.pdf"
PREVIEW_PDF = OUT / "fig1_three_to_one_3d_preview.pdf"
PREVIEW_PNG = OUT / "fig1_three_to_one_3d_preview.png"
FINAL_PDF = HERE.parents[1] / "figures" / "fig1_method_3d.pdf"
INPUT = HERE / "assets" / "method_scene_3d_three_obstacles_input.json"
scene = json.loads(INPUT.read_text(encoding="utf-8"))
p = np.asarray(scene["start_m"], dtype=float)
v = np.asarray(scene["initial_velocity_mps"], dtype=float)
goal = np.asarray(scene["goal_m"], dtype=float)
obstacles = np.asarray(scene["obstacle_centers_m"], dtype=float)
r_obs = float(scene["obstacle_radius_m"])
r_vehicle = float(scene["vehicle_radius_m"])
planner = GeofencePlanner(scene["dynamics"])
H = int(scene["horizon_steps"])
assert H == planner.prm["horizon"]
assert len(obstacles) in (3, 4)
assert all(not outside_workspace(c) for c in [p, goal, *obstacles])
assert all(np.linalg.norm(obstacles - item, axis=1).min() >= r_obs + r_vehicle
           for item in [p, goal])
assert all(np.linalg.norm(obstacles[i] - obstacles[j]) >= 2 * r_obs
           for i in range(len(obstacles)) for j in range(i + 1, len(obstacles)))

g_hat = (goal - p) / np.linalg.norm(goal - p)
rollouts, scores, contacts, boundaries = [], [], [], []
for direction in planner._candidates(g_hat):
    state, velocity = p.copy(), v.copy()
    points = [state.copy()]
    contact = boundary = False
    for _ in range(H):
        state, velocity = planner._rollout_step(state, velocity, direction, planner.prm)
        points.append(state.copy())
        boundary = outside_workspace(state)
        contact = bool(np.linalg.norm(obstacles - state, axis=1).min()
                       < r_obs + r_vehicle)
        if contact or boundary:
            break
    rollouts.append(np.asarray(points))
    contacts.append(contact)
    boundaries.append(boundary)
    scores.append(np.linalg.norm(goal - p) - np.linalg.norm(goal - state)
                  - (planner.prm["collision_penalty"] if contact or boundary else 0))
selected_index = int(np.argmax(scores))
assert np.allclose(planner.plan(p, v, goal, obstacles),
                   planner._candidates(g_hat)[selected_index], atol=1e-12)

BLUE, GREEN, RED = "#1677b8", "#338f48", "#ce3429"
fig = plt.figure(figsize=(294 / 72, 284 / 72), facecolor="white")
ax = fig.add_subplot(111, projection="3d", proj_type="ortho")
ax.set_position([0.005, 0.13, 0.98, 0.88])

theta, phi = np.mgrid[0:2 * np.pi:20j, 0:np.pi:13j]
for center in obstacles:
    xs = center[0] + r_obs * np.cos(theta) * np.sin(phi)
    ys = center[1] + r_obs * np.sin(theta) * np.sin(phi)
    zs = center[2] + r_obs * np.cos(phi)
    ax.plot_surface(xs, ys, zs, color="#949aa2", alpha=0.25,
                    linewidth=0, antialiased=True, shade=True)
    ax.plot_wireframe(xs, ys, zs, color="#747a83", alpha=0.10,
                      linewidth=0.35, rstride=4, cstride=4)

for index, path in enumerate(rollouts):
    if index == selected_index:
        continue
    predicted_failure = contacts[index] or boundaries[index]
    ax.plot(path[:, 0], path[:, 1], path[:, 2],
            color=RED if predicted_failure else GREEN,
            linestyle="--" if predicted_failure else "-",
            linewidth=1.1, alpha=0.84)
selected = rollouts[selected_index]
ax.plot(selected[:, 0], selected[:, 1], selected[:, 2],
        color=BLUE, linewidth=2.8, zorder=8)
ax.scatter(*selected[-1], facecolor="white", edgecolor=BLUE,
           s=27, linewidth=1.1, depthshade=False, zorder=10)
ax.scatter(*p, color="#17212e", s=44, depthshade=False, zorder=10)
ax.scatter(*goal, color=BLUE, marker="*", s=155,
           depthshade=False, zorder=10)
ax.text(p[0], p[1], p[2] + 2.5,
        "UAV", fontsize=8.4, color="#17212e")
ax.text(goal[0] - 3.5, goal[1], goal[2] + 2.7,
        "goal", fontsize=8.4, color=BLUE)

ax.set_xlim(35, 98)
ax.set_ylim(105, 157)
ax.set_zlim(26, 61)
ax.set_xticks([40, 60, 80])
ax.set_yticks([110, 130, 150])
ax.set_zticks([30, 40, 50, 60])
ax.set_xlabel("x (m)", fontsize=8.0, labelpad=-1)
ax.set_ylabel("y (m)", fontsize=8.0, labelpad=-1)
ax.set_zlabel("")
ax.tick_params(labelsize=7.6, pad=0)
ax.set_box_aspect((1.65, 1.13, 0.74), zoom=1.01)
ax.view_init(elev=23, azim=-66)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor("#d8dde3")
    axis._axinfo["grid"]["color"] = (0.85, 0.88, 0.91, 0.48)
    axis._axinfo["grid"]["linewidth"] = 0.45

fig.text(0.91, 0.83, "z (m)", fontsize=8.0, ha="center", va="center",
         color="#17212e")

key = [
    Line2D([0], [0], color=BLUE, lw=2.8, label="selected"),
    Line2D([0], [0], color=GREEN, lw=1.2, label="other safe"),
    Line2D([0], [0], color=RED, lw=1.2, ls="--", label="predicted contact"),
]
fig.legend(handles=key, loc="lower center", bbox_to_anchor=(0.50, 0.025),
           ncol=3, frameon=False, fontsize=7.1, columnspacing=0.95,
           handlelength=1.8, handletextpad=0.45)
fig.savefig(PANEL_PDF, facecolor="white")
plt.close(fig)


doc = fitz.open()
page = doc.new_page(width=393, height=304)
page.insert_font(fontname="FigureArial", fontfile=r"C:\Windows\Fonts\arial.ttf")
page.insert_font(fontname="FigureArialBold", fontfile=r"C:\Windows\Fonts\arialbd.ttf")
INK = (0.12, 0.20, 0.31)
NAVY = (0.11, 0.25, 0.43)
PALE = (0.93, 0.96, 0.99)
ORANGE = (0.75, 0.39, 0.09)
GOLD = (0.98, 0.90, 0.77)


def box_text(rect, label, size, color=INK, font="FigureArial"):
    remaining = page.insert_textbox(rect, label, fontsize=size,
                                    fontname=font, color=color, align=1,
                                    lineheight=1.08)
    if remaining < 0:
        raise ValueError(f"Text overflow: {label!r}")


box_text(fitz.Rect(4, 2, 389, 18),
         "Per-agent receding-horizon planning in 3D",
         size=9.0, font="FigureArialBold")
box_text(fitz.Rect(3, 20, 99, 33), "(a) Decision loop",
         size=7.9, font="FigureArialBold")
box_text(fitz.Rect(100, 20, 390, 33),
         "(b) Candidate rollouts at one decision step",
         size=7.9, font="FigureArialBold")

flow = [
    ("Observe local state", "pose, speed, goal\nand obstacles"),
    ("Generate K = 15", "yaw x pitch motion\ndirections"),
    ("Roll out H = 20", "turn-constrained\n3D prediction"),
    ("Score candidates", "goal progress -\nfailure penalty"),
    ("Execute first step", "of selected candidate\nthen replan"),
]
left, right, bh = 11.5, 96, 41
ys = [39, 87, 135, 183, 231]
for index, ((head, body), top) in enumerate(zip(flow, ys)):
    fill = NAVY if index == 0 else GOLD if index == 4 else PALE
    edge = ORANGE if index == 4 else NAVY
    page.draw_rect(fitz.Rect(left, top, right, top + bh),
                   color=edge, fill=fill, width=0.9)
    color = (1, 1, 1) if index == 0 else INK
    box_text(fitz.Rect(left + 2, top + 3.0, right - 2, top + 17),
             head, size=7.0, color=color, font="FigureArialBold")
    box_text(fitz.Rect(left + 3, top + 20, right - 3, top + 40),
             body, size=6.55, color=color)
    if index < 4:
        mid = (left + right) / 2
        yy = top + bh
        page.draw_line(fitz.Point(mid, yy), fitz.Point(mid, yy + 6.7),
                       color=INK, width=0.95)
        page.draw_line(fitz.Point(mid, yy + 6.7),
                       fitz.Point(mid - 2.4, yy + 3.6), color=INK, width=0.95)
        page.draw_line(fitz.Point(mid, yy + 6.7),
                       fitz.Point(mid + 2.4, yy + 3.6), color=INK, width=0.95)

page.draw_line(fitz.Point(53.5, 272), fitz.Point(53.5, 287),
               color=ORANGE, width=1.2)
page.draw_line(fitz.Point(53.5, 287), fitz.Point(5, 287),
               color=ORANGE, width=1.2)
page.draw_line(fitz.Point(5, 287), fitz.Point(5, 58),
               color=ORANGE, width=1.2)
page.draw_line(fitz.Point(5, 58), fitz.Point(11.5, 58),
               color=ORANGE, width=1.2)
page.draw_line(fitz.Point(11.5, 58), fitz.Point(8.7, 55.4),
               color=ORANGE, width=1.2)
page.draw_line(fitz.Point(11.5, 58), fitz.Point(8.7, 60.6),
               color=ORANGE, width=1.2)

panel = fitz.open(PANEL_PDF)
page.show_pdf_page(fitz.Rect(99, 29, 393, 313), panel, 0,
                   clip=fitz.Rect(0, 0, 294, 284))
page.draw_rect(fitz.Rect(99, 304, 393, 314), color=None, fill=(1, 1, 1))
doc.save(PREVIEW_PDF, garbage=4, deflate=True)
doc.save(FINAL_PDF, garbage=4, deflate=True)
page.get_pixmap(matrix=fitz.Matrix(240 / 72, 240 / 72),
                alpha=False).save(PREVIEW_PNG)
print(f"Wrote figure: {FINAL_PDF}; preview: {PREVIEW_PNG}")
metadata = {
    "status": "generated_method_figure_in_manuscript",
    "input": str(INPUT),
    "dynamics_source_sha256": hashlib.sha256(
        (R9_SNAPSHOT / "validation_r9" / "engine.py").read_bytes()).hexdigest(),
    "candidate_count": len(rollouts),
    "obstacle_count": len(obstacles),
    "selected_candidate_zero_based": selected_index,
    "predicted_contact_count": sum(contacts),
    "predicted_boundary_count": sum(boundaries),
    "selected_min_center_distance_m": float(min(
        np.linalg.norm(obstacles - state, axis=1).min() for state in selected[1:])),
    "contact_center_distance_m": r_obs + r_vehicle,
    "final_figure": str(FINAL_PDF),
}
(OUT / "fig1_three_to_one_3d_provenance.json").write_text(
    json.dumps(metadata, indent=2), encoding="utf-8")
