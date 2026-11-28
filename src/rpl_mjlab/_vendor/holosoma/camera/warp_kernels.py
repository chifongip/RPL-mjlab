import warp as wp

NO_HIT_RAY_VAL = wp.constant(1000.0)


@wp.kernel
def project_ray_axes(
    inverse_intrinsics: wp.array3d[float],
    ray_x: wp.array3d[float],
    ray_y: wp.array3d[float],
):
    world, camera, pixel = wp.tid()
    # The inverse pinhole matrix has no skew, so x and y are separable.
    if pixel < ray_x.shape[2]:
        ray_x[world, camera, pixel] = inverse_intrinsics[world, camera, 0] * float(pixel) + inverse_intrinsics[world, camera, 2]
    if pixel < ray_y.shape[2]:
        ray_y[world, camera, pixel] = inverse_intrinsics[world, camera, 5] * float(pixel) + inverse_intrinsics[world, camera, 6]


@wp.kernel
def rotate_center_rays(
    cam_quats: wp.array2d[wp.quat],
    ray_x: wp.array3d[float],
    ray_y: wp.array3d[float],
    center_rays: wp.array2d[wp.vec3],
):
    world, camera = wp.tid()
    u = ray_x[world, camera, ray_x.shape[2] // 2]
    v = ray_y[world, camera, ray_y.shape[2] // 2]
    center_rays[world, camera] = wp.normalize(wp.quat_rotate(cam_quats[world, camera], wp.vec3(u, v, 1.0)))


@wp.kernel
def depth_range_dynamic_per_env_fov_kernel(
    terrain_id: wp.uint64,
    robot_ids: wp.array(dtype=wp.uint64),
    body_poss: wp.array(dtype=wp.vec3, ndim=2),
    body_quats: wp.array(dtype=wp.quat, ndim=2),
    cam_poss: wp.array(dtype=wp.vec3, ndim=2),
    cam_quats: wp.array(dtype=wp.quat, ndim=2),
    ray_x: wp.array3d[float],
    ray_y: wp.array3d[float],
    center_rays: wp.array2d[wp.vec3],
    body_radii: wp.array[float],
    far_plane: float,
    pixels: wp.array(dtype=wp.float32, ndim=4),
):
    env_id, cam_id, x, y = wp.tid()

    cam_pos = cam_poss[env_id, cam_id]
    cam_quat = cam_quats[env_id, cam_id]

    uv = wp.vec3(ray_x[env_id, cam_id, x], ray_y[env_id, cam_id, y], 1.0)
    ro = cam_pos
    rd = wp.normalize(wp.quat_rotate(cam_quat, uv))
    mul = wp.clamp(wp.dot(rd, center_rays[env_id, cam_id]), 1.0e-6, 1.0)

    best = wp.float32(NO_HIT_RAY_VAL)
    far_bound_world = wp.float32(far_plane)

    for b in range(body_radii.shape[0]):
        offset = ro - body_poss[env_id, b]
        # Use the infinite line for a conservative rejection, including inside hits.
        radius = body_radii[b]
        if wp.length_sq(wp.cross(offset, rd)) > radius * radius:
            continue
        qb = body_quats[env_id, b]
        ro_l = wp.quat_rotate_inv(qb, offset)
        rd_l = wp.quat_rotate_inv(qb, rd)

        t = float(0.0)
        u = float(0.0)
        v = float(0.0)
        sign = float(0.0)
        n = wp.vec3()
        f = int(0)

        if wp.mesh_query_ray(robot_ids[b], ro_l, rd_l, far_bound_world / mul, t, u, v, sign, n, f):
            d = mul * t
            if (best == NO_HIT_RAY_VAL) or (d < best):
                best = d
                far_bound_world = best

    t = float(0.0)
    u = float(0.0)
    v = float(0.0)
    sign = float(0.0)
    n = wp.vec3()
    f = int(0)

    if wp.mesh_query_ray(terrain_id, ro, rd, far_bound_world / mul, t, u, v, sign, n, f):
        best = mul * t

    pixels[env_id, cam_id, y, x] = best
