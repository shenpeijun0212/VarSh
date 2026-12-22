/* Dense packed trees. Each row accumulates stages in sklearn fit order. */
#include <stdint.h>
#include <stddef.h>
void evaluate_trees(const float *x, const int64_t *feature,
                    const int64_t *left, const int64_t *right,
                    const double *threshold, const double *value,
                    double *score, size_t rows, size_t cols,
                    size_t trees, size_t nodes, size_t classes, size_t depth,
                    double rate) {
    for (size_t t = 0; t < trees; ++t) {
        size_t base = t * nodes;
        size_t cls = t % classes;
        for (size_t q = 0; q < rows; ++q) {
            size_t p = base;
            for (size_t level = 0; level < depth; ++level) {
                p = base + (x[q * cols + feature[p]] <= threshold[p] ? left[p] : right[p]);
            }
            score[q * classes + cls] += rate * value[p];
        }
    }
}

