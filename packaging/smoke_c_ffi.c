#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sub_voxelpack.h"

int main(void) {
    const char *ver = sub_voxelpack_version();
    if (!ver || strlen(ver) == 0) {
        return 1;
    }
    const float pos[24] = {
        -0.5f, -0.5f, -0.5f,  0.5f, -0.5f, -0.5f,
         0.5f,  0.5f, -0.5f, -0.5f,  0.5f, -0.5f,
        -0.5f, -0.5f,  0.5f,  0.5f, -0.5f,  0.5f,
         0.5f,  0.5f,  0.5f, -0.5f,  0.5f,  0.5f
    };
    const uint32_t idx[36] = {
        0, 2, 1, 0, 3, 2,  4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4,  2, 3, 7, 2, 7, 6,
        0, 4, 7, 0, 7, 3,  1, 2, 6, 1, 6, 5
    };
    SubVoxelPackGrid *grid = NULL;
    SubVoxelPackInfo info;
    memset(&info, 0, sizeof(info));
    int32_t rc = sub_voxelpack_voxelize_gwn(pos, 8, idx, 12, 0.1f, 0.5f, &grid, &info);
    if (rc != SUB_VOXELPACK_OK || !grid || info.brick_count == 0) {
        fprintf(stderr, "voxelize failed: rc=%d err=%s\n", rc, sub_voxelpack_last_error());
        return 1;
    }

    uint8_t *wire = NULL;
    size_t wire_len = 0;
    rc = sub_voxelpack_encode(grid, true, &wire, &wire_len);
    if (rc != SUB_VOXELPACK_OK || !wire || wire_len < 64) {
        fprintf(stderr, "encode failed: rc=%d err=%s\n", rc, sub_voxelpack_last_error());
        sub_voxelpack_grid_free(grid);
        return 1;
    }

    SubVoxelPackMeshStats gstats, sstats;
    memset(&gstats, 0, sizeof(gstats));
    memset(&sstats, 0, sizeof(sstats));
    if (sub_voxelpack_mesh_greedy(grid, true, &gstats) != SUB_VOXELPACK_OK || gstats.emitted_quads == 0) {
        sub_voxelpack_free(wire, wire_len);
        sub_voxelpack_grid_free(grid);
        return 1;
    }
    if (sub_voxelpack_mesh_surface_nets(grid, 2, &sstats) != SUB_VOXELPACK_OK || sstats.vertex_count == 0) {
        sub_voxelpack_free(wire, wire_len);
        sub_voxelpack_grid_free(grid);
        return 1;
    }

    sub_voxelpack_free(wire, wire_len);
    sub_voxelpack_grid_free(grid);

    if (sub_voxelpack_decode(NULL, 0, &grid, &info) != SUB_VOXELPACK_ERR_NULL) {
        return 1;
    }
    printf("smoke_c_ffi ok (SubVoxelPack %s)\n", ver);
    return 0;
}
