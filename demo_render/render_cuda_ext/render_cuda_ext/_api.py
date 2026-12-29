import torch

try:
    import frustum_cull_ext as _frustum_cull_ext
    import voxel_morton_ext as _voxel_morton_ext
except ModuleNotFoundError as exc:
    if exc.name not in {"frustum_cull_ext", "voxel_morton_ext"}:
        raise
    raise ModuleNotFoundError(
        f"Missing video rendering extension '{exc.name}'. From the repository root, run "
        "`cd demo_render/render_cuda_ext && python setup.py build_ext --inplace` "
        "in the same Python environment. For GLB-only export with batch_demo.py, "
        "use --no_render --save_glb.",
        name=exc.name,
    ) from exc


def voxelize_frame(pts_xyz: torch.Tensor, pts_rgb: torch.Tensor, voxel_size: float):
    return _voxel_morton_ext.voxelize_frame(pts_xyz, pts_rgb, voxel_size)


def frustum_cull(
    pts: torch.Tensor,
    R_cw: torch.Tensor,
    t_cw: torch.Tensor,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    W: int,
    H: int,
    near_plane: float,
    far_plane: float,
):
    return _frustum_cull_ext.frustum_cull(
        pts,
        R_cw,
        t_cw,
        fx,
        fy,
        cx,
        cy,
        W,
        H,
        near_plane,
        far_plane,
    )
