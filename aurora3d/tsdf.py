import numpy as np
import open3d as o3d


def integrate(scene, voxel_size=0.02, sdf_trunc=0.08, depth_trunc=4.0, step=1):
    intr = o3d.camera.PinholeCameraIntrinsic(
        scene.width, scene.height,
        scene.intrinsic[0, 0], scene.intrinsic[1, 1],
        scene.intrinsic[0, 2], scene.intrinsic[1, 2],
    )
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    n = 0
    for frame in scene.iter_frames(step=step, with_seg=False):
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(frame.color)),
            o3d.geometry.Image(np.ascontiguousarray(frame.depth)),
            depth_scale=1.0, depth_trunc=depth_trunc, convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intr, np.linalg.inv(frame.pose))
        n += 1
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    return mesh, n


def clean(mesh, min_triangles=200):
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    clusters, counts, _ = mesh.cluster_connected_triangles()
    clusters, counts = np.asarray(clusters), np.asarray(counts)
    mesh.remove_triangles_by_mask(counts[clusters] < min_triangles)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh
