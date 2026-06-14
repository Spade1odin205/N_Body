#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <omp.h>
#include "physics.h"
#include "particle.h"

// Tham số giới hạn (Theta): 
// - 0.0 = All-Pairs (rất chậm, chính xác tuyệt đối)
// - 1.0 = Xấp xỉ rất nhiều (cực nhanh, kém chính xác)
// - 0.5 = Ngưỡng tiêu chuẩn cho Barnes-Hut
#define THETA 0.5
#define MAX_DEPTH 50

typedef struct OctreeNode {
    double mass;
    double cx, cy, cz;
    double x, y, z;
    double size;
    int particle_idx;
    struct OctreeNode* children[8];
    int is_leaf;
} OctreeNode;

OctreeNode* create_node(double x, double y, double z, double size) {
    OctreeNode* n = (OctreeNode*)malloc(sizeof(OctreeNode));
    n->mass = 0.0; n->cx = 0.0; n->cy = 0.0; n->cz = 0.0;
    n->x = x; n->y = y; n->z = z; n->size = size;
    n->particle_idx = -1;
    n->is_leaf = 1;
    for (int i = 0; i < 8; i++) n->children[i] = NULL;
    return n;
}

void free_node(OctreeNode* node) {
    if (!node) return;
    if (!node->is_leaf) {
        for (int i = 0; i < 8; i++) free_node(node->children[i]);
    }
    free(node);
}

int get_octant(OctreeNode* node, double x, double y, double z) {
    int oct = 0;
    if (x >= node->x) oct |= 1;
    if (y >= node->y) oct |= 2;
    if (z >= node->z) oct |= 4;
    return oct;
}

void update_cm(OctreeNode* node, double m, double x, double y, double z) {
    double total_mass = node->mass + m;
    node->cx = (node->cx * node->mass + x * m) / total_mass;
    node->cy = (node->cy * node->mass + y * m) / total_mass;
    node->cz = (node->cz * node->mass + z * m) / total_mass;
    node->mass = total_mass;
}

void insert(OctreeNode* node, int p_idx, ParticleSystem* sys, int depth) {
    if (node->is_leaf) {
        if (node->particle_idx == -1) {
            // Leaf rỗng -> Gắn hạt vào
            node->particle_idx = p_idx;
            node->mass = sys->mass[p_idx];
            node->cx = sys->x[p_idx];
            node->cy = sys->y[p_idx];
            node->cz = sys->z[p_idx];
        } else if (node->particle_idx == p_idx || depth > MAX_DEPTH) {
            // Trường hợp 2 hạt ở cùng một vị trí chính xác tuyệt đối hoặc quá sâu
            update_cm(node, sys->mass[p_idx], sys->x[p_idx], sys->y[p_idx], sys->z[p_idx]);
        } else {
            // Đã có 1 hạt -> Tách Node thành 8 nhánh (Octree)
            int old_p = node->particle_idx;
            node->particle_idx = -1;
            node->is_leaf = 0;
            
            // Đẩy hạt cũ xuống
            int oct_old = get_octant(node, sys->x[old_p], sys->y[old_p], sys->z[old_p]);
            double new_size = node->size / 2.0;
            double nx = node->x + (oct_old & 1 ? new_size/2.0 : -new_size/2.0);
            double ny = node->y + (oct_old & 2 ? new_size/2.0 : -new_size/2.0);
            double nz = node->z + (oct_old & 4 ? new_size/2.0 : -new_size/2.0);
            node->children[oct_old] = create_node(nx, ny, nz, new_size);
            insert(node->children[oct_old], old_p, sys, depth + 1);
            
            // Đẩy hạt mới xuống
            int oct_new = get_octant(node, sys->x[p_idx], sys->y[p_idx], sys->z[p_idx]);
            if (node->children[oct_new] == NULL) {
                nx = node->x + (oct_new & 1 ? new_size/2.0 : -new_size/2.0);
                ny = node->y + (oct_new & 2 ? new_size/2.0 : -new_size/2.0);
                nz = node->z + (oct_new & 4 ? new_size/2.0 : -new_size/2.0);
                node->children[oct_new] = create_node(nx, ny, nz, new_size);
            }
            insert(node->children[oct_new], p_idx, sys, depth + 1);
            
            // Cập nhật khối lượng và tâm của node hiện tại
            update_cm(node, sys->mass[p_idx], sys->x[p_idx], sys->y[p_idx], sys->z[p_idx]);
        }
    } else {
        // Node nội bộ -> Tiếp tục đi xuống
        int oct = get_octant(node, sys->x[p_idx], sys->y[p_idx], sys->z[p_idx]);
        if (node->children[oct] == NULL) {
            double new_size = node->size / 2.0;
            double nx = node->x + (oct & 1 ? new_size/2.0 : -new_size/2.0);
            double ny = node->y + (oct & 2 ? new_size/2.0 : -new_size/2.0);
            double nz = node->z + (oct & 4 ? new_size/2.0 : -new_size/2.0);
            node->children[oct] = create_node(nx, ny, nz, new_size);
        }
        insert(node->children[oct], p_idx, sys, depth + 1);
        update_cm(node, sys->mass[p_idx], sys->x[p_idx], sys->y[p_idx], sys->z[p_idx]);
    }
}

void calc_force(OctreeNode* node, int p_idx, ParticleSystem* sys, double* fx, double* fy, double* fz) {
    if (node->mass == 0) return;
    
    double dx = node->cx - sys->x[p_idx];
    double dy = node->cy - sys->y[p_idx];
    double dz = node->cz - sys->z[p_idx];
    double r2 = dx*dx + dy*dy + dz*dz + SOFTENING*SOFTENING;
    double r = sqrt(r2);
    
    if (node->is_leaf) {
        if (node->particle_idx != p_idx && node->particle_idx != -1) {
            double f = sys->mass[p_idx] * node->mass / (r2 * r);
            *fx += f * dx;
            *fy += f * dy;
            *fz += f * dz;
        }
    } else {
        // Kiểm tra ngưỡng MAC (Multipole Acceptance Criterion)
        if (node->size / r < THETA) {
            double f = sys->mass[p_idx] * node->mass / (r2 * r);
            *fx += f * dx;
            *fy += f * dy;
            *fz += f * dz;
        } else {
            // Không đủ xa -> Đi sâu hơn vào các nhánh con
            for (int i = 0; i < 8; i++) {
                if (node->children[i] != NULL) {
                    calc_force(node->children[i], p_idx, sys, fx, fy, fz);
                }
            }
        }
    }
}

/* ============================================================
 *  Tính lực Barnes-Hut đa luồng (Tối ưu Memory - Không Private Buffer)
 * ============================================================ */
void physics_compute_forces_bh(ParticleSystem *sys, int num_threads) {
    physics_reset_forces(sys);
    
    if (sys->n == 0) return;
    
    // 1. Tìm Bounding Box
    double min_x = sys->x[0], max_x = sys->x[0];
    double min_y = sys->y[0], max_y = sys->y[0];
    double min_z = sys->z[0], max_z = sys->z[0];
    for (int i = 1; i < sys->n; i++) {
        if (sys->x[i] < min_x) min_x = sys->x[i];
        if (sys->x[i] > max_x) max_x = sys->x[i];
        if (sys->y[i] < min_y) min_y = sys->y[i];
        if (sys->y[i] > max_y) max_y = sys->y[i];
        if (sys->z[i] < min_z) min_z = sys->z[i];
        if (sys->z[i] > max_z) max_z = sys->z[i];
    }
    double max_dx = max_x - min_x;
    double max_dy = max_y - min_y;
    double max_dz = max_z - min_z;
    double max_span = max_dx;
    if (max_dy > max_span) max_span = max_dy;
    if (max_dz > max_span) max_span = max_dz;
    max_span *= 1.01; 
    
    double cx = (min_x + max_x) / 2.0;
    double cy = (min_y + max_y) / 2.0;
    double cz = (min_z + max_z) / 2.0;
    
    // 2. Xây dựng cây Octree
    OctreeNode* root = create_node(cx, cy, cz, max_span);
    for (int i = 0; i < sys->n; i++) {
        insert(root, i, sys, 0);
    }
    
    // 3. Tính toán lực Barnes-Hut đa luồng
    int nthreads = (num_threads > 0) ? num_threads : omp_get_max_threads();
    omp_set_num_threads(nthreads);
    int n = sys->n;
    
    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < n; i++) {
        double lfx = 0.0, lfy = 0.0, lfz = 0.0;
        
        // Gọi hàm đệ quy duyệt cây cho hạt i
        calc_force(root, i, sys, &lfx, &lfy, &lfz);
        
        // Ghi trực tiếp vào mảng toàn cục của hạt i (An toàn tuyệt đối, loại bỏ Cache Miss)
        sys->fx[i] = lfx;
        sys->fy[i] = lfy;
        sys->fz[i] = lfz;
    }
    
    free_node(root);
}
