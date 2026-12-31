/*
 * SubVoxelPack C99 FFI header
 * Copyright (c) 2026 Sub-Net e.U. and SubVoxelPack contributors
 * License: MITNC-1.1 (see LICENSE)
 */

#ifndef SUB_VOXELPACK_H
#define SUB_VOXELPACK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_VOXELPACK_VERSION_MAJOR 0
#define SUB_VOXELPACK_VERSION_MINOR 1
#define SUB_VOXELPACK_VERSION_PATCH 0
#define SUB_VOXELPACK_VERSION_STRING "0.1.0"

#define SUB_VOXELPACK_OK 0
#define SUB_VOXELPACK_ERR_NULL -1
#define SUB_VOXELPACK_ERR_ARG -2
#define SUB_VOXELPACK_ERR_CODEC -3
#define SUB_VOXELPACK_ERR_MATH -4
#define SUB_VOXELPACK_ERR_PANIC -5

typedef struct SubVoxelPackGrid SubVoxelPackGrid;

typedef struct SubVoxelPackInfo {
    uint8_t brick_edge;
    uint8_t channel_mode;
    uint8_t coord_frame;
    uint8_t lod_levels;
    float voxel_size_m;
    uint32_t brick_count;
    uint32_t palette_count;
    uint32_t dag_node_count;
} SubVoxelPackInfo;

typedef struct SubVoxelPackMeshStats {
    size_t vertex_count;
    size_t index_count;
    size_t raw_quads;
    size_t emitted_quads;
} SubVoxelPackMeshStats;

/* Borrowed strings. Never modify or free them. Version is static. The error
 * buffer lives until thread exit, is local to the calling thread and is
 * overwritten on each status-returning call. Copy it before the next call. */
const char *sub_voxelpack_version(void);
const char *sub_voxelpack_last_error(void);

/* All pointers must be non-null and naturally aligned. Each input must be
 * readable within one allocation for the call, at most PTRDIFF_MAX bytes.
 * Positions and indices contain three elements per vertex and triangle,
 * respectively. Outputs must be exclusively writable and disjoint from one
 * another and inputs. Outputs are assigned only on success. SVP1 supports
 * PaletteU8 (mode 0). Mesh statistics cover all full-resolution bricks.
 * Keep handles live during use. Return each owned grid exactly once with
 * sub_voxelpack_grid_free and each encoded byte buffer with its original
 * length to sub_voxelpack_free. Both free functions accept NULL. */
int32_t sub_voxelpack_decode(const uint8_t *bytes, size_t len, SubVoxelPackGrid **out_grid, SubVoxelPackInfo *out_info);
int32_t sub_voxelpack_encode(const SubVoxelPackGrid *grid, bool compress_rans, uint8_t **out_bytes, size_t *out_len);
int32_t sub_voxelpack_voxelize_gwn(const float *positions, size_t vert_count, const uint32_t *indices, size_t tri_count, float voxel_size_m, float threshold, SubVoxelPackGrid **out_grid, SubVoxelPackInfo *out_info);
int32_t sub_voxelpack_mesh_surface_nets(const SubVoxelPackGrid *grid, uint32_t smooth_iters, SubVoxelPackMeshStats *out_stats);
int32_t sub_voxelpack_mesh_greedy(const SubVoxelPackGrid *grid, bool compute_ao, SubVoxelPackMeshStats *out_stats);
void sub_voxelpack_grid_free(SubVoxelPackGrid *grid);
void sub_voxelpack_free(uint8_t *ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif
