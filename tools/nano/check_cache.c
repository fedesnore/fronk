/* Exercise the head's actual routing code without loading weights. Only
 * the copy of the slot indices to Metal is replaced by a host copy. */
#include "ds4.c"
#include <assert.h>

static int32_t uploaded[640];

int ds4_gpu_tensor_write(ds4_gpu_tensor *p, uint64_t off, const void *buf, uint64_t bytes) {
    assert(!p && !off && bytes <= sizeof uploaded);
    memcpy(uploaded, buf, bytes);
    return 1;
}

int main(void) {
    static ds4_m5_gpu_graph g;
    static int32_t ids[640], slots[640], top[640], keys[1024], map[44 * 512];
    static float weights[640];
    fn.ids = ids;
    fn.weights = weights;
    fn.hot = true;
    g.ssd_streaming = true;
    g.ssd_n_slots = 1024;
    g.ssd_top_idx_host = top;
    g.ssd_slots_host = slots;
    g.ssd_layer_slot = map;
    g.ssd_slot_key = keys;
    pc.mode = 2;
    memset(map, -1, sizeof map);

    /* Equal frequencies break ties by expert ID. The first 512 slots
     * belong to the predictor, leaving 18 per routed layer. */
    for (unsigned j = 0; j < 390; j++) {
        ids[j] = j % 39;
        weights[j] = .1f;
    }
    assert(fn_select_hot(&g, 5, 4) == 0);
    assert(fn_select_hot(&g, 5, 39) == 18);
    assert(pc_plan(&g, 5, 39) == 180);
    for (unsigned j = 0; j < 390; j++)
        assert(weights[j] == (ids[j] < 18 ? 0 : .1f));
    for (int i = 0; i < 18; i++) {
        assert(top[i] == i);
        map[5 * 512 + i] = 512 + i;
        keys[512 + i] = (5 << 16) | i;
    }
    fn.seeded[5] = 18;
    assert(fn_partition(&g, 5, 39) == 180);
    assert(fn.lookups == 0);

    fn.decode = true;
    for (unsigned rows = 1; rows <= 16; rows++) {
        fn_verifying = rows > 1;
        for (unsigned hits = 0; hits <= 10; hits++) {
            for (unsigned j = 0; j < rows * 10; j++) {
                ids[j] = j % 10 + (j % 10 < hits ? 0 : 80);
                weights[j] = (j % 10 + 1) * .01f;
            }
            assert(fn_partition(&g, 6, rows) == 0);
            assert(fn_partition(&g, 5, rows) == hits * rows);
            for (unsigned j = 0; j < rows * 10; j++) {
                assert(weights[j] == (j % 10 < hits ? 0 : (j % 10 + 1) * .01f));
                if (hits) assert(uploaded[j] == (j % 10 < hits ? 512 + ids[j] : -1));
            }
        }
    }
    assert(fn.hits * 2 == fn.lookups);
    return 0;
}
