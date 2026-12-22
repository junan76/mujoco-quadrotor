"""Optional C++ rate PID adapter. Loading this module never loads native code."""
import ctypes

import numpy as np

from .control import ControlParameters, _positive, _vector


class NativeRateController:
    """Own one native rate controller; explicitly close it or use a context manager."""

    def __init__(self, library, parameters=ControlParameters(), kp=(.025, .025, .015),
                 ki=(.004, .004, .002), kd=(0., 0., 0.)):
        self.parameters = parameters
        self.kp, self.ki, self.kd = (_vector(v, 3, n) for v, n in
                                    ((kp, 'kp'), (ki, 'ki'), (kd, 'kd')))
        if any(np.any(v < 0) for v in (self.kp, self.ki, self.kd)):
            raise ValueError('PID gains must be nonnegative')
        self._lib = ctypes.CDLL(str(library))
        p = ctypes.POINTER(ctypes.c_double)
        lib = self._lib
        lib.qr_version.argtypes, lib.qr_version.restype = [], ctypes.c_int
        if lib.qr_version() != 1:
            raise RuntimeError('incompatible native controller ABI')
        lib.qr_create.argtypes, lib.qr_create.restype = [p, p, p, p, p, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int
        lib.qr_destroy.argtypes, lib.qr_destroy.restype = [ctypes.c_void_p], None
        lib.qr_reset.argtypes, lib.qr_reset.restype = [ctypes.c_void_p], ctypes.c_int
        lib.qr_get_state.argtypes = lib.qr_set_state.argtypes = [ctypes.c_void_p, p]
        lib.qr_get_state.restype = lib.qr_set_state.restype = ctypes.c_int
        lib.qr_update.argtypes = [ctypes.c_void_p, p, p, ctypes.c_double, p, p]
        lib.qr_update.restype = ctypes.c_int
        self._handle = ctypes.c_void_p()
        arrays = [self._array(v) for v in (self.kp, self.ki, self.kd,
                  parameters.max_torque, parameters.rate_integral_limit)]
        self._check(lib.qr_create(*arrays, ctypes.byref(self._handle)))

    @staticmethod
    def _array(values):
        return (ctypes.c_double * len(values))(*values)

    @staticmethod
    def _check(code):
        if code:
            raise ValueError(f'native controller rejected input (status {code})')

    def _open(self):
        if not self._handle:
            raise RuntimeError('native controller is closed')
        return self._handle

    def snapshot(self):
        state = (ctypes.c_double * 10)()
        self._check(self._lib.qr_get_state(self._open(), state))
        return tuple(state)

    def restore(self, state):
        state = _vector(state, 10, 'state')
        self._check(self._lib.qr_set_state(self._open(), self._array(state)))

    @property
    def integral(self):
        return np.array(self.snapshot()[:3])

    @property
    def previous(self):
        state = self.snapshot()
        return np.array(state[3:6]) if state[9] else None

    @property
    def output(self):
        return np.array(self.snapshot()[6:9])

    def update(self, rates, target, dt, residual=(0., 0., 0.)):
        rates, target, residual = (_vector(v, 3, n) for v, n in
                                   ((rates, 'rates'), (target, 'target'),
                                    ((0., 0., 0.) if residual is None else residual, 'residual')))
        dt = _positive(dt, 'dt')
        out = (ctypes.c_double * 3)()
        self._check(self._lib.qr_update(self._open(), self._array(rates), self._array(target),
                                        dt, self._array(residual), out))
        return tuple(out)

    def reset(self):
        self._check(self._lib.qr_reset(self._open()))

    def close(self):
        if getattr(self, '_handle', None):
            self._lib.qr_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()
