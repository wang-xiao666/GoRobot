from pathlib import Path

import moderngl as gl
import numpy as np

from .scenes import CENTER, FIELD, SIDE, direction, pitch


class Bench:
    def __init__(self, side=SIDE, samples=3, hero=False):
        self.ctx = ctx = gl.create_standalone_context(backend="egl", require=430)
        vertex = """#version 430
        void main() {
            gl_Position = vec4(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1., 0., 1.);
        }"""
        self.program = ctx.program(
            vertex_shader=vertex, fragment_shader=Path(__file__).with_name("bench.frag").read_text()
        )
        self.vao = ctx.vertex_array(self.program, [])
        self.fbo = ctx.simple_framebuffer((side if hero else side * 2, side))
        self.fbo.use()
        self.set(side=float(side), centerZ=CENTER, field=FIELD, samples=samples, hero=int(hero))

    def set(self, **kwargs):
        for name, value in kwargs.items():
            self.program[name].value = value

    def render(self, s, pose):
        self.set(
            tip=pose[:3],
            toolAxis=direction(pose[3:5]),
            turns=pose[5],
            bore=s["bore"],
            radius=s["diameter"] / 2,
            lead=pitch(s["diameter"]) if s["task"] == "thread" else 0.0,
            boreAxis=direction(np.tan(np.radians(s["angles"]))),
            light=s["light"],
        )
        self.vao.render(vertices=3)
        return np.frombuffer(self.fbo.read(), np.uint8).reshape(self.fbo.height, self.fbo.width, 3)
