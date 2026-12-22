"""Passive desktop display. All OpenGL resources stay on the calling thread."""

from contextlib import contextmanager

import glfw
import mujoco


@contextmanager
def open_window(model):
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed. Use --headless without a display.")
    try:
        window = glfw.create_window(960, 720, "Quadrotor | L0", None, None)
        if not window:
            raise RuntimeError("Could not create OpenGL window")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        try:
            yield Display(window, model, context)
        finally:
            context.free()
    finally:
        glfw.terminate()


class Display:
    def __init__(self, window, model, context):
        self.window = window
        self.model = model
        self.context = context
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, self.camera)
        self.camera.azimuth = 120
        self.camera.elevation = -30
        self.camera.distance = .75
        self.scene = mujoco.MjvScene(model, maxgeom=100)
        self.options = mujoco.MjvOption()

    def is_running(self):
        return not glfw.window_should_close(self.window)

    def draw(self, data):
        glfw.poll_events()
        if glfw.get_key(self.window, glfw.KEY_ESCAPE) == glfw.PRESS:
            glfw.set_window_should_close(self.window, True)
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height or not self.is_running():
            return
        self.camera.lookat[:] = data.qpos[:3]
        mujoco.mjv_updateScene(self.model, data, self.options, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scene, self.context)
        glfw.swap_buffers(self.window)
