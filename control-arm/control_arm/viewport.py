"""Qt mouse/pixels -> MuJoCo camera and perturbation -> app.py target events.

BallDrag retains the selected target and pointer position. View mode uses
MuJoCo's native perspective scale. World constraints project a camera-plane
displacement at the ball's depth onto the chosen axes.
"""
from dataclasses import dataclass
import math

import mujoco as mj
import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from .backend.tracker.simulation import BALL_BODY, BALL_GEOM

VIEW_MODE = "视图"


@dataclass
class BallDrag:
    session: str
    group: str | None  # None selects the vision sphere
    anchor: np.ndarray
    pixel: C.QPointF
    mode: str
    rotating: bool
    perturb: mj.MjvPerturb | None = None


class Viewport(W.QLabel):
    targetSelected = C.Signal(str)
    targetMoved = C.Signal(str, str, object)
    targetRotated = C.Signal(str, str, object)
    visionBallMoved = C.Signal(str, object)
    tcpDraftMoved = C.Signal(object, object)
    assemblyDraftMoved = C.Signal(object, object)

    def __init__(self, live_view):
        super().__init__("正在加载三维场景")
        self.live_view = live_view
        self.setObjectName("viewport")
        self.setAlignment(C.Qt.AlignmentFlag.AlignCenter)
        self.setFocusPolicy(C.Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(400, 300)
        self.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Ignored)
        self.renderer = self.view = self.render_data = None
        self.camera = mj.MjvCamera()
        self.options = mj.MjvOption()
        self.options.sitegroup[3:5] = 0
        self.group = None
        self.axes = True
        self.space_active = False
        self.collision_overlay = False
        self.highlight_joint = None
        self.highlight_bodies = frozenset()
        self.drag_axis = VIEW_MODE
        self.drag = self.previous = self.render_key = None
        self.selected_ball = None
        self.saved_view = None
        self.vision_view = False
        self.tcp_drag = self.tcp_drag_pose = None
        self.target_rotation = None

    def home(self):
        scene = self.view.scene if self.view is not None else None
        if self.vision_view and scene is not None and scene.stereo_mocap is not None:
            view = self.live_view()
            ball = view.mocap[scene.stereo_mocap] if view.session == self.view.session else self.view.mocap[scene.stereo_mocap]
            base = np.array([.08, 0., .45])
            self.camera.lookat[:] = (ball+base)/2
            self.camera.distance = max(2.45, 1.65*np.linalg.norm(ball-base)+.4)
            self.camera.azimuth, self.camera.elevation = 132., -20.
            return
        dual = scene is not None and len(scene.groups) == 2
        self.camera.lookat[:] = [.08, 0, .53] if dual else [.05, 0, .49]
        self.camera.distance = 1.95 if dual else 1.65
        if scene is not None and scene.assembly:
            self.camera.lookat[:] = scene.model.stat.center
            self.camera.distance = max(.25, 1.7*scene.model.stat.extent)
        self.camera.azimuth, self.camera.elevation = 142., -18.

    def show_vision(self, enabled):
        if enabled == self.vision_view:
            return
        self.vision_view = enabled
        if enabled:
            if self.view is not None:
                self.saved_view = (self.camera.lookat.copy(), self.camera.distance,
                                   self.camera.azimuth, self.camera.elevation)
            self.home()
        elif self.saved_view is not None:
            self.camera.lookat[:], self.camera.distance, self.camera.azimuth, self.camera.elevation = self.saved_view
            self.saved_view = None
        else:
            self.home()

    def close_renderer(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None

    def draw(self, view):
        if self.view is None or self.view.session != view.session:
            retain_camera = (self.view is not None and view.session.startswith("preview-")
                             and self.view.session.startswith("preview-")
                             and self.view.scene.name == view.scene.name)
            self.view = view
            if not retain_camera:
                self.saved_view = None
                self.home()
            self.drag = self.tcp_drag = self.tcp_drag_pose = None
            self.target_rotation = None
            self.selected_ball = None
            self.render_data = mj.MjData(view.scene.model)
        self.view = view
        model = view.scene.model
        width, height = min(self.width(), int(model.vis.global_.offwidth), 850), min(
            self.height(), int(model.vis.global_.offheight), 690)
        key = (view.session, width, height)
        if key != self.render_key:
            self.close_renderer()
            self.renderer = mj.Renderer(model, height=height, width=width, max_geom=4500)
            self.render_key = key
        data = self.render_data
        data.qpos[:] = view.qpos
        data.mocap_pos[:] = view.mocap
        mj.mj_forward(model, data)
        self.renderer.update_scene(data, camera=self.camera, scene_option=self.options)
        scene = self.renderer.scene
        highlight = next((j for j in view.scene.registry.joints if j.key == self.highlight_joint), None)
        highlight_body = model.jnt_bodyid[highlight.id] if highlight is not None else -1
        collision_geoms = (set(view.scene.collision_pairs.ravel()) if self.collision_overlay
                           and view.session.startswith("preview-") else set())
        for i in range(scene.ngeom):
            geom = scene.geoms[i]
            if geom.objtype != mj.mjtObj.mjOBJ_GEOM:
                continue
            body = model.body(model.geom_bodyid[geom.objid]).name
            if (body == "target_point" or body in view.scene.inactive_markers
                    or (view.mode == "hardware" and "target" in body)):
                geom.rgba[:] = 0
            elif geom.objid in collision_geoms:
                geom.rgba[:] = [1., .40, .09, .52]
            elif model.geom_bodyid[geom.objid] in self.highlight_bodies:
                geom.rgba[:3] = .52 * geom.rgba[:3] + .48 * np.array([.15, .64, 1.])
            if model.geom_bodyid[geom.objid] == highlight_body:
                geom.rgba[:] = [1., .76, .15, 1.]
        if highlight is not None:
            self._sphere(scene, data.xanchor[highlight.id], [1., .76, .15, .80], .012)
            self._axes(scene, data.xanchor[highlight.id], data.xmat[highlight_body].reshape(3, 3), .075)
        if self.axes:
            self._axes(scene, np.zeros(3), np.eye(3), .13)
            group = self.group if self.group in view.arms else next(iter(view.arms))
            if view.mode == "simulation" or view.preview_group == group or view.arms[group].tcp is not None:
                for j in view.scene.axes[group]:
                    body = int(model.jnt_bodyid[j.id])
                    self._axes(scene, data.xpos[body], data.xmat[body].reshape(3, 3), .035)
                key = view.arms[group].tcp_key
                if key:
                    pose = view.scene.pose(data, key)
                    self._axes(scene, pose[:3, 3], pose[:3, :3], .08)
        gizmo = self._gizmo()
        if gizmo:
            _, key, _ = gizmo
            pose = self.tcp_drag_pose if self.tcp_drag_pose is not None else view.scene.pose(data, key)
            self._sphere(scene, pose[:3, 3], [1., .46, .15, .65], .015)
            self._axes(scene, pose[:3, 3], pose[:3, :3], .10)
        if self.group in view.arms and view.arms[self.group].target:
            target = view.arms[self.group].target
            drawn_target = self._manual_target(self.group, view)
            if target.source == "stereo" or (view.mode == "hardware" and
                                             (len(view.arms) > 1 or drawn_target is not None)):
                color = [.3, 1., .4, .6] if target.source == "stereo" else [.3, .78, 1., .75]
                self._sphere(scene, np.asarray(target.xyz), color, .022)
            if self.space_active and drawn_target and drawn_target.quaternion is not None:
                matrix = np.empty(9)
                mj.mju_quat2Mat(matrix, np.asarray(drawn_target.quaternion))
                self._axes(scene, np.asarray(target.xyz), matrix.reshape(3, 3), .10)
        rgb = np.ascontiguousarray(self.renderer.render())
        image = G.QImage(rgb.data, width, height, 3*width, G.QImage.Format.Format_RGB888)
        self.setPixmap(G.QPixmap.fromImage(image).scaled(self.size(), C.Qt.AspectRatioMode.KeepAspectRatio,
                                                         C.Qt.TransformationMode.SmoothTransformation))

    @staticmethod
    def _axes(scene, position, rotation, length):
        for axis, color in enumerate(([1., .20, .22, 1], [.25, 1., .40, 1], [.25, .65, 1., 1])):
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                           np.eye(3).flatten(), np.asarray(color, dtype=np.float32))
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, .002, position,
                             position + rotation[:, axis]*length)
            scene.ngeom += 1

    @staticmethod
    def _sphere(scene, xyz, color, radius):
        mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                       np.full(3, radius), xyz, np.eye(3).flatten(), np.asarray(color, dtype=np.float32))
        scene.ngeom += 1

    def _ray(self, pixel):
        cameras = self.renderer.scene.camera
        first, second = cameras[0], cameras[1]
        origin = (first.pos + second.pos)/2
        forward, up = first.forward, first.up
        right = np.cross(forward, up)
        pixmap = self.pixmap()
        width, height = pixmap.width(), pixmap.height()
        lx = (pixel.x() - (self.width()-width)/2)/width
        ly = (pixel.y() - (self.height()-height)/2)/height
        y = first.frustum_top + ly*(first.frustum_bottom-first.frustum_top)
        x = first.frustum_center + (lx-.5)*(first.frustum_top-first.frustum_bottom)*width/height
        direction = forward*first.frustum_near + right*x + up*y
        return origin.astype(float), direction.astype(float)/np.linalg.norm(direction)

    def _point_at_depth(self, pixel, anchor):
        origin, ray = self._ray(pixel)
        forward = self.renderer.scene.camera[0].forward
        return origin + ray * (np.dot(forward, anchor-origin) / np.dot(forward, ray))

    def _intersection(self, pixel, anchor):
        # The model draft gizmos retain the original world-axis picking.
        mode = "XY" if self.drag_axis == VIEW_MODE else self.drag_axis
        origin, ray = self._ray(pixel)
        if len(mode) == 1:
            axis = np.eye(3)["XYZ".index(mode)]
            dot = np.dot(axis, ray)
            denom = 1-dot**2
            if denom < 1e-4:
                return None
            offset = origin-anchor
            return anchor+axis*((np.dot(axis, offset)-dot*np.dot(ray, offset))/denom)
        normal = np.eye(3)["XYZ".index(next(a for a in "XYZ" if a not in mode))]
        denom = np.dot(normal, ray)
        if abs(denom) < 1e-4:
            return None
        depth = np.dot(normal, anchor-origin)/denom
        return origin+ray*depth if depth > 0 else None

    def _manual_target(self, group, view=None):
        view = self.live_view() if view is None else view
        arm = view.arms.get(group) if view.session == self.view.session else None
        if arm is None or arm.source == "stereo":
            return None
        if view.mode == "hardware" and (not self.space_active or len(view.arms) != 1
                                        or view.preview_group or arm.tcp is None or arm.algorithm != "PSO"):
            return None
        return arm.manual

    def _vision_ball(self):
        view = self.live_view()
        marker = view.scene.stereo_mocap
        if view.session == self.view.session and view.mode == "simulation" and marker is not None:
            return view.mocap[marker]
        return None

    def _start_native_drag(self, event, body, anchor, group, quaternion=None):
        model = self.view.scene.model
        pert = mj.MjvPerturb()
        pert.select = model.body(body).id
        mj.mjv_initPerturb(model, self.render_data, self.renderer.scene, pert)
        pert.refpos[:] = pert.refselpos[:] = anchor
        if quaternion is not None:
            pert.refquat[:] = quaternion
        self.drag = BallDrag(self.view.session, group, anchor, event.position(),
                             VIEW_MODE, quaternion is not None, pert)

    def mousePressEvent(self, event):
        self.previous = event.position()
        if not self.renderer:
            return
        if not event.modifiers() & C.Qt.KeyboardModifier.ControlModifier:
            return
        gizmo = self._gizmo()
        if gizmo:
            self._press_gizmo(event, gizmo[1])
            return
        origin, ray = self._ray(event.position())
        left, right = C.Qt.MouseButton.LeftButton, C.Qt.MouseButton.RightButton
        ball = self._vision_ball()
        if ball is not None and np.dot(ball-origin, ray) > 0.:
            radius = self.view.scene.model.geom(BALL_GEOM).size[0]
            if np.linalg.norm(np.cross(ball-origin, ray)) <= radius:
                if event.button() == right:
                    self._start_native_drag(event, BALL_BODY, ball, None)
                    return
                if event.button() == left and self.drag_axis != VIEW_MODE:
                    self.drag = BallDrag(self.view.session, None, ball, event.position(),
                                         self.drag_axis, False)
                    return
        target = self._manual_target(self.group)
        if not target:
            return
        anchor = np.asarray(target.xyz)
        if (self.selected_ball != self.group
                and np.linalg.norm(np.cross(anchor-origin, ray)) > .085):
            return
        if self.drag_axis == VIEW_MODE and event.button() in (left, right):
            quaternion = target.quaternion if event.button() == left and self._can_rotate_target() else None
            self._start_native_drag(event, self.view.scene.markers[self.group], anchor, self.group, quaternion)
        elif event.button() == left:
            self.drag = BallDrag(self.view.session, self.group, anchor, event.position(),
                                 self.drag_axis, False)
        elif event.button() == C.Qt.MouseButton.RightButton and self._can_rotate_target():
            self.target_rotation = (self.view.session, self.group, np.asarray(target.quaternion),
                                    self._rotation_axis(), event.position().x())

    def mouseDoubleClickEvent(self, event):
        if (event.button() != C.Qt.MouseButton.LeftButton or not self.renderer
                or self.view.session.startswith("preview-")):
            return
        origin, ray = self._ray(event.position())
        hits = []
        for group in self.view.arms:
            target = self._manual_target(group)
            if target:
                offset = np.asarray(target.xyz) - origin
                if np.dot(offset, ray) > 0.:
                    hits.append((np.linalg.norm(np.cross(offset, ray)), group))
        if hits and min(hits)[0] <= .085:
            self.selected_ball = min(hits)[1]
            self.targetSelected.emit(self.selected_ball)

    def _can_rotate_target(self):
        if not self.space_active:
            return False
        target = self._manual_target(self.group)
        return target is not None and target.quaternion is not None

    def _rotation_axis(self):
        mode = "XY" if self.drag_axis == VIEW_MODE else self.drag_axis
        axis = mode if len(mode) == 1 else next(a for a in "XYZ" if a not in mode)
        return np.eye(3)["XYZ".index(axis)]

    @staticmethod
    def _drag_rotation(axis, dx):
        quat = np.empty(4)
        mj.mju_axisAngle2Quat(quat, axis, math.radians(.5*dx))
        return quat

    def _gizmo(self):
        if self.view is not None and self.view.session.startswith("preview-"):
            return self.view.scene.preview_tcp or self.view.scene.preview_mount
        return None

    def _press_gizmo(self, event, key):
        pose = self.view.scene.pose(self.render_data, key)
        anchor = pose[:3, 3]
        origin, ray = self._ray(event.position())
        if np.linalg.norm(np.cross(anchor-origin, ray)) > .085:
            return
        if event.button() == C.Qt.MouseButton.LeftButton:
            hit = self._intersection(event.position(), anchor)
            if hit is not None:
                self.tcp_drag = (pose, anchor-hit, event.position().x())
        elif event.button() == C.Qt.MouseButton.RightButton:
            self.tcp_drag = (pose, None, event.position().x())

    def _move_tcp(self, pixel):
        initial, offset, start_x = self.tcp_drag
        pose = initial.copy()
        if offset is not None:
            hit = self._intersection(pixel, initial[:3, 3])
            if hit is None or np.linalg.norm(hit+offset-initial[:3, 3]) > 4.:
                return
            pose[:3, 3] = hit+offset
        else:
            matrix = np.empty(9)
            quat = self._drag_rotation(self._rotation_axis(), pixel.x()-start_x)
            mj.mju_quat2Mat(matrix, quat)
            pose[:3, :3] = matrix.reshape(3, 3) @ initial[:3, :3]
        self.tcp_drag_pose = pose

    def _move_ball(self, event):
        drag = self.drag
        available = (self._vision_ball() is not None if drag.group is None else
                     drag.group == self.group and self._manual_target(drag.group) is not None)
        if drag.session != self.view.session or not available:
            self.drag = None
            return
        pos = event.position()
        if drag.mode == VIEW_MODE:
            delta = (pos - drag.pixel) / self.pixmap().height()
            drag.pixel = pos
            mouse = mj.mjtMouse
            horizontal = bool(event.modifiers() & C.Qt.KeyboardModifier.ShiftModifier)
            if drag.rotating:
                if not self._can_rotate_target():
                    return
                action = mouse.mjMOUSE_ROTATE_H if horizontal else mouse.mjMOUSE_ROTATE_V
            else:
                action = mouse.mjMOUSE_MOVE_H if horizontal else mouse.mjMOUSE_MOVE_V
            mj.mjv_movePerturb(self.view.scene.model, self.render_data, action, delta.x(), delta.y(),
                               self.renderer.scene, drag.perturb)
            if drag.rotating:
                self.targetRotated.emit(drag.session, drag.group, drag.perturb.refquat.copy())
                return
            xyz = drag.perturb.refpos.copy()
        else:
            shift = (self._point_at_depth(pos, drag.anchor)
                     - self._point_at_depth(drag.pixel, drag.anchor))
            shift *= [axis in drag.mode for axis in "XYZ"]
            xyz = drag.anchor + shift
        if drag.group is None:
            self.visionBallMoved.emit(drag.session, xyz)
        else:
            self.targetMoved.emit(drag.session, drag.group, xyz)

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self.tcp_drag is not None:
            self._move_tcp(pos)
        elif self.target_rotation is not None:
            session, group, initial, axis, start_x = self.target_rotation
            if self.view.session == session and self.group == group and self._can_rotate_target():
                quat = np.empty(4)
                mj.mju_mulQuat(quat, self._drag_rotation(axis, pos.x()-start_x), initial)
                self.targetRotated.emit(session, group, quat)
        elif self.drag is not None:
            self._move_ball(event)
        elif self.previous is not None:
            delta = pos-self.previous
            if event.buttons() & C.Qt.MouseButton.LeftButton:
                self.camera.azimuth -= .35*delta.x()
                self.camera.elevation = np.clip(self.camera.elevation-.35*delta.y(), -87, 87)
            if event.buttons() & C.Qt.MouseButton.RightButton:
                theta = math.radians(self.camera.azimuth)
                right = np.array([-math.sin(theta), math.cos(theta), 0])
                self.camera.lookat[:] += .002*self.camera.distance*(-delta.x()*right + delta.y()*np.array([0, 0, 1]))
        self.previous = pos

    def mouseReleaseEvent(self, event):
        gizmo = self._gizmo()
        if gizmo and self.tcp_drag_pose is not None:
            scene = self.view.scene
            parent = scene.pose(self.render_data, gizmo[2])
            signal = self.tcpDraftMoved if scene.preview_tcp else self.assemblyDraftMoved
            signal.emit(gizmo, np.linalg.solve(parent, self.tcp_drag_pose))
        self.tcp_drag = self.tcp_drag_pose = None
        self.target_rotation = None
        self.previous = self.drag = None

    def wheelEvent(self, event):
        if self.drag is None:
            self.camera.distance = np.clip(self.camera.distance*math.exp(-event.angleDelta().y()/950), .25, 8.)
