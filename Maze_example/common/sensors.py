"""
Onboard sensor models (for the Python simulation / videos, not used for control)
  attitude: attitude from acceleration and yaw by differential flatness, as in the SO3 controller: body z axis = thrust direction = (a + g e3)/|.|,
            body x axis = projection of the yaw direction onto the plane normal to the thrust
  imu:      accelerometer = specific force in the body frame R^T (a + g e3) (about [0, 0, 9.81] when hovering); gyroscope = body angular velocity (difference of consecutive attitudes)
  DepthCamera: pinhole depth camera with the same intrinsics as pcl_render_node in the ROS simulation (params/camera.yaml: 640x480, fx=fy=387.2),
            optical axis = body x axis (nose), no mounting offset (as cam02body of pcl_render_node);
            rays are intersected with pillars, boxes, the room walls / floor / ceiling; pixel values are the z depth in the camera frame (as the ROS depth image).
            walls are the true room bounds room.x/y/z (in the ROS simulation the walls are shifted out by wall_offset, which is for the planner)
"""
import numpy as np

G = 9.81          # as g_ in SO3Control
ATT_TAU = 0.05    # first-order time constant (s) of the thrust direction (attitude) following the acceleration: motors 1/30 s + attitude loop.
                  # the ideal double integrator's acceleration jumps every 20 ms; without this lag the gyroscope shows unrealistic spikes


def from_log(log, dt):
    """Sensor quantities from the simulation log: actual acceleration (velocity difference) → lagged attitude → IMU readings"""
    X = log["x"]
    acc = np.diff(X[:, 3:], axis=0, prepend=np.zeros((1, 3))) / dt     # at rest at the start
    acc_f = np.zeros_like(acc)
    k = 1.0 - np.exp(-dt / ATT_TAU)
    for i in range(1, len(acc)):
        acc_f[i] = acc_f[i - 1] + k * (acc[i] - acc_f[i - 1])
    R = attitude(acc_f, log["yaw"])
    f, w = imu(acc, R, dt)
    return {"R": R, "rpy": euler_rpy(R), "accel": f, "gyro": w}


def attitude(acc, yaw):
    """acc: (N, 3) acceleration in the world frame, yaw: (N,) → R: (N, 3, 3), columns are the body x/y/z axes in the world frame"""
    acc, yaw = np.atleast_2d(acc), np.atleast_1d(yaw)
    zb = acc + np.array([0.0, 0.0, G])
    zb /= np.linalg.norm(zb, axis=1, keepdims=True)
    xc = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=1)
    yb = np.cross(zb, xc)
    yb /= np.linalg.norm(yb, axis=1, keepdims=True)
    xb = np.cross(yb, zb)
    return np.stack([xb, yb, zb], axis=2)


def euler_rpy(R):
    """ZYX Euler angles (roll, pitch, yaw), (N, 3)"""
    roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    pitch = -np.arcsin(np.clip(R[:, 2, 0], -1.0, 1.0))
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    return np.stack([roll, pitch, yaw], axis=1)


def imu(acc, R, dt):
    """Returns (accelerometer (N,3) m/s^2, gyroscope (N,3) rad/s), both in the body frame"""
    f = np.einsum("nji,nj->ni", R, acc + np.array([0.0, 0.0, G]))
    dR = np.einsum("nji,njk->nik", R[:-1], R[1:])                     # R_k^T R_{k+1}
    v = 0.5 * np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], axis=1)
    s = np.linalg.norm(v, axis=1, keepdims=True)                     # sin θ
    theta = np.arctan2(s, 0.5 * (np.trace(dR, axis1=1, axis2=2)[:, None] - 1.0))
    w = v * np.where(s > 1e-9, theta / np.maximum(s, 1e-12), 1.0) / dt   # logarithm map of the rotation matrix
    return f, np.concatenate([w[:1], w], axis=0)


class DepthCamera:
    # camera intrinsics of the ROS simulation (uav_simulator/local_sensing/params/camera.yaml)
    WIDTH, HEIGHT = 640, 480
    FX = FY = 387.229248046875
    CX, CY = 321.04638671875, 243.44969177246094
    # optical frame → body frame (cam02body of pcl_render_node): optical z = body x, optical x = -body y, optical y = -body z
    R_BC = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

    def __init__(self, scene, downsample=4, max_range=5.0):
        """downsample: render at a reduced resolution (same look, faster); max_range: pixels beyond the range are invalid (NaN)"""
        self.sc = scene
        self.max_range = max_range
        self.w, self.h = self.WIDTH // downsample, self.HEIGHT // downsample
        u = (np.arange(self.w) + 0.5) * downsample - 0.5
        v = (np.arange(self.h) + 0.5) * downsample - 0.5
        U, V = np.meshgrid(u, v)
        # rays in the optical frame with z component 1: the ray parameter t is the depth
        self.rays_c = np.stack([(U - self.CX) / self.FX, (V - self.CY) / self.FY, np.ones_like(U)], -1).reshape(-1, 3)
        self.hfov = np.degrees(2 * np.arctan(self.WIDTH / 2 / self.FX))

    def render(self, p, R, dyn_cyl=None):
        """p: body position (3,), R: body attitude (3,3), dyn_cyl: cylinders of the moving obstacles at this time (M, 5) -> depth image (h, w) in m, NaN = invalid"""
        sc = self.sc
        d = self.rays_c @ (R @ self.R_BC).T                     # ray directions in the world frame (not normalized)
        with np.errstate(divide="ignore", invalid="ignore"):
            # six faces of the room: rays leave from inside the room, take the minimum exit distance over the axes
            t1, t2 = (sc.lo - p) / d, (sc.hi - p) / d
            t = np.nanmin(np.where(np.isfinite(t1) & np.isfinite(t2), np.maximum(t1, t2), np.inf), axis=1)
            # vertical cylinders (side surface)
            for cx, cy, r, z0, z1 in (sc.cyl if dyn_cyl is None else np.concatenate([sc.cyl, dyn_cyl])):
                ox, oy = p[0] - cx, p[1] - cy
                a = d[:, 0] ** 2 + d[:, 1] ** 2
                b = 2 * (ox * d[:, 0] + oy * d[:, 1])
                c = ox ** 2 + oy ** 2 - r ** 2
                disc = b ** 2 - 4 * a * c
                tc = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
                z = p[2] + tc * d[:, 2]
                hit = (disc >= 0) & (tc > 0) & (z >= z0) & (z <= z1)
                t = np.where(hit, np.minimum(t, tc), t)
            # boxes (slab method)
            for cx, cy, cz, hx, hy, hz in sc.box:
                lo, hi = np.array([cx - hx, cy - hy, cz - hz]), np.array([cx + hx, cy + hy, cz + hz])
                a1, a2 = (lo - p) / d, (hi - p) / d
                tn = np.nanmax(np.minimum(a1, a2), axis=1)
                tf = np.nanmin(np.maximum(a1, a2), axis=1)
                hit = (tn <= tf) & (tn > 0)
                t = np.where(hit, np.minimum(t, tn), t)
        t = np.where(t <= self.max_range, t, np.nan)
        return t.reshape(self.h, self.w)
