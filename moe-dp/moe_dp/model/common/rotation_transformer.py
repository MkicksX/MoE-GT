from typing import Union
import functools

import numpy as np
import torch

try:
    import pytorch3d.transforms as pt
except ImportError:  # pragma: no cover - exercised in local environments without pytorch3d
    pt = None
    from scipy.spatial.transform import Rotation


def _torch_matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def _torch_rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    a1 = d6[..., 0:3]
    a2 = d6[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    a2_proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(a2 - a2_proj, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def _scipy_input(x: Union[np.ndarray, torch.Tensor]):
    is_numpy = isinstance(x, np.ndarray)
    if is_numpy:
        return x, True, None, None
    return x.detach().cpu().numpy(), False, x.device, x.dtype


def _restore_type(x: np.ndarray, is_numpy: bool, device, dtype):
    if is_numpy:
        return x
    return torch.from_numpy(x).to(device=device, dtype=dtype)


def _axis_angle_to_matrix(x):
    array, is_numpy, device, dtype = _scipy_input(x)
    y = Rotation.from_rotvec(array.reshape(-1, 3)).as_matrix().reshape(*array.shape[:-1], 3, 3)
    return _restore_type(y, is_numpy, device, dtype)


def _matrix_to_axis_angle(x):
    array, is_numpy, device, dtype = _scipy_input(x)
    y = Rotation.from_matrix(array.reshape(-1, 3, 3)).as_rotvec().reshape(*array.shape[:-2], 3)
    return _restore_type(y, is_numpy, device, dtype)


def _quaternion_to_matrix(x):
    array, is_numpy, device, dtype = _scipy_input(x)
    # scipy expects xyzw, repo uses wxyz in this path
    quat_xyzw = np.concatenate([array[..., 1:], array[..., :1]], axis=-1)
    y = Rotation.from_quat(quat_xyzw.reshape(-1, 4)).as_matrix().reshape(*array.shape[:-1], 3, 3)
    return _restore_type(y, is_numpy, device, dtype)


def _matrix_to_quaternion(x):
    array, is_numpy, device, dtype = _scipy_input(x)
    quat_xyzw = Rotation.from_matrix(array.reshape(-1, 3, 3)).as_quat().reshape(*array.shape[:-2], 4)
    quat_wxyz = np.concatenate([quat_xyzw[..., 3:], quat_xyzw[..., :3]], axis=-1)
    return _restore_type(quat_wxyz, is_numpy, device, dtype)


def _matrix_to_rotation_6d(x):
    if isinstance(x, np.ndarray):
        return x[..., :2, :].reshape(*x.shape[:-2], 6)
    return _torch_matrix_to_rotation_6d(x)


def _rotation_6d_to_matrix(x):
    if isinstance(x, np.ndarray):
        return _torch_rotation_6d_to_matrix(torch.from_numpy(x)).numpy()
    return _torch_rotation_6d_to_matrix(x)


class _FallbackTransforms:
    axis_angle_to_matrix = staticmethod(_axis_angle_to_matrix)
    matrix_to_axis_angle = staticmethod(_matrix_to_axis_angle)
    quaternion_to_matrix = staticmethod(_quaternion_to_matrix)
    matrix_to_quaternion = staticmethod(_matrix_to_quaternion)
    rotation_6d_to_matrix = staticmethod(_rotation_6d_to_matrix)
    matrix_to_rotation_6d = staticmethod(_matrix_to_rotation_6d)


if pt is None:
    pt = _FallbackTransforms()


class RotationTransformer:
    valid_reps = [
        'axis_angle',
        'euler_angles',
        'quaternion',
        'rotation_6d',
        'matrix'
    ]

    def __init__(self,
            from_rep='axis_angle',
            to_rep='rotation_6d',
            from_convention=None,
            to_convention=None):
        """
        Valid representations

        Always use matrix as intermediate representation.
        """
        assert from_rep != to_rep
        assert from_rep in self.valid_reps
        assert to_rep in self.valid_reps
        if from_rep == 'euler_angles':
            assert from_convention is not None
        if to_rep == 'euler_angles':
            assert to_convention is not None

        forward_funcs = list()
        inverse_funcs = list()

        if from_rep != 'matrix':
            funcs = [
                getattr(pt, f'{from_rep}_to_matrix'),
                getattr(pt, f'matrix_to_{from_rep}')
            ]
            if from_convention is not None:
                funcs = [functools.partial(func, convention=from_convention)
                    for func in funcs]
            forward_funcs.append(funcs[0])
            inverse_funcs.append(funcs[1])

        if to_rep != 'matrix':
            funcs = [
                getattr(pt, f'matrix_to_{to_rep}'),
                getattr(pt, f'{to_rep}_to_matrix')
            ]
            if to_convention is not None:
                funcs = [functools.partial(func, convention=to_convention)
                    for func in funcs]
            forward_funcs.append(funcs[0])
            inverse_funcs.append(funcs[1])

        inverse_funcs = inverse_funcs[::-1]

        self.forward_funcs = forward_funcs
        self.inverse_funcs = inverse_funcs

    @staticmethod
    def _apply_funcs(x: Union[np.ndarray, torch.Tensor], funcs: list) -> Union[np.ndarray, torch.Tensor]:
        x_ = x
        if isinstance(x, np.ndarray):
            x_ = torch.from_numpy(x) if any(func in (_torch_matrix_to_rotation_6d, _torch_rotation_6d_to_matrix) for func in funcs) else x
        for func in funcs:
            x_ = func(x_)
        if isinstance(x, np.ndarray) and isinstance(x_, torch.Tensor):
            x_ = x_.numpy()
        return x_

    def forward(self, x: Union[np.ndarray, torch.Tensor]
        ) -> Union[np.ndarray, torch.Tensor]:
        return self._apply_funcs(x, self.forward_funcs)

    def inverse(self, x: Union[np.ndarray, torch.Tensor]
        ) -> Union[np.ndarray, torch.Tensor]:
        return self._apply_funcs(x, self.inverse_funcs)


def test():
    tf = RotationTransformer()

    rotvec = np.random.uniform(-2*np.pi, 2*np.pi, size=(1000, 3))
    rot6d = tf.forward(rotvec)
    new_rotvec = tf.inverse(rot6d)

    diff = Rotation.from_rotvec(rotvec) * Rotation.from_rotvec(new_rotvec).inv()
    dist = diff.magnitude()
    assert dist.max() < 1e-5

    tf = RotationTransformer('rotation_6d', 'matrix')
    rot6d_wrong = rot6d + np.random.normal(scale=0.1, size=rot6d.shape)
    mat = tf.forward(rot6d_wrong)
    mat_det = np.linalg.det(mat)
    assert np.allclose(mat_det, 1, atol=1e-5)
