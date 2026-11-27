import warp as wp

NO_HIT_RAY_VAL = wp.constant(1000.0)


@wp.kernel
def depth_range_dynamic_per_env_fov_kernel(
    terrain_id: wp.uint64,
    robot_ids: wp.array(dtype=wp.uint64),
    body_poss: wp.array(dtype=wp.vec3, ndim=2),
    body_quats: wp.array(dtype=wp.quat, ndim=2),
    cam_poss: wp.array(dtype=wp.vec3, ndim=2),
    cam_quats: wp.array(dtype=wp.quat, ndim=2),
    K_inv_array: wp.array(dtype=wp.float32, ndim=3),  # [num_envs, num_sensors, 16]
    far_plane: float,
    pixels: wp.array(dtype=wp.float32, ndim=4),
    c_x: int,
    c_y: int,
    calculate_depth: bool,
    num_bodies: int,
):
    env_id, cam_id, x, y = wp.tid()

    cam_pos = cam_poss[env_id, cam_id]
    cam_quat = cam_quats[env_id, cam_id]

    K_inv = wp.mat44(
        K_inv_array[env_id, cam_id, 0],  K_inv_array[env_id, cam_id, 1],  K_inv_array[env_id, cam_id, 2],  K_inv_array[env_id, cam_id, 3],
        K_inv_array[env_id, cam_id, 4],  K_inv_array[env_id, cam_id, 5],  K_inv_array[env_id, cam_id, 6],  K_inv_array[env_id, cam_id, 7],
        K_inv_array[env_id, cam_id, 8],  K_inv_array[env_id, cam_id, 9],  K_inv_array[env_id, cam_id, 10], K_inv_array[env_id, cam_id, 11],
        K_inv_array[env_id, cam_id, 12], K_inv_array[env_id, cam_id, 13], K_inv_array[env_id, cam_id, 14], K_inv_array[env_id, cam_id, 15],
    )

    uv = wp.transform_vector(K_inv, wp.vec3(float(x), float(y), 1.0))
    uv_c = wp.transform_vector(K_inv, wp.vec3(float(c_x), float(c_y), 1.0))

    ro = cam_pos
    rd = wp.normalize(wp.quat_rotate(cam_quat, uv))
    rd_c = wp.normalize(wp.quat_rotate(cam_quat, uv_c))

    mul = wp.float32(1.0)
    if calculate_depth:
        d = wp.dot(rd, rd_c)
        eps = wp.float32(1.0e-6)
        d = wp.max(d, eps)
        d = wp.min(d, wp.float32(1.0))
        mul = d

    best = wp.float32(NO_HIT_RAY_VAL)
    far_bound_world = wp.float32(far_plane)

    for b in range(num_bodies):
        qb = body_quats[env_id, b]
        tb = body_poss[env_id, b]
        ro_l = wp.quat_rotate_inv(qb, ro - tb)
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
