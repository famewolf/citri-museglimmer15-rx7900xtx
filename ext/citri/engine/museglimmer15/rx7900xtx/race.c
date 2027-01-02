#include "bindings.h"
#include "race.h"

// draw(row, count, temperature, top_p, min_p, seed, position): the id of the
// token that wins, from a row of pairs of token and logit.
static VALUE draw(VALUE self, VALUE row, VALUE count, VALUE temperature, VALUE top_p, VALUE min_p, VALUE seed, VALUE position) {
    int n = NUM2INT(count);
    if (n < 1 || n > CITRI_RACE_CANDIDATES) rb_raise(rb_eRangeError, "invalid number of candidates");
    const CitriCandidate *candidates = citri_buffer_input(row, n * sizeof(CitriCandidate));
    return UINT2NUM(citri_race_draw(candidates, n, NUM2DBL(temperature), NUM2DBL(top_p), NUM2DBL(min_p),
                                    NUM2ULL(seed), NUM2ULL(position)));
}

// tree(lattice, count, temperature, seed, position): [[chance, id, parent row], ...]
static VALUE tree(VALUE self, VALUE lattice, VALUE count, VALUE temperature, VALUE seed, VALUE position) {
    long bytes = 272 * sizeof(float), depths = RSTRING_LEN(StringValue(lattice)) / bytes;
    int n = NUM2INT(count);
    double t = NUM2DBL(temperature);
    if (n < 1 || n > CITRI_TREE_NODES || depths < 1 || depths > CITRI_TREE_NODES || RSTRING_LEN(lattice) % bytes || !(t >= 0))
        rb_raise(rb_eArgError, "invalid tree");
    CitriNode nodes[CITRI_TREE_NODES];
    n = citri_race_tree((const float *)RSTRING_PTR(lattice), (int)depths, n, t, NUM2ULL(seed), NUM2ULL(position), nodes);
    VALUE result = rb_ary_new_capa(n);
    for (int i = 0; i < n; ++i)
        rb_ary_push(result, rb_ary_new_from_args(3, DBL2NUM(nodes[i].chance), UINT2NUM(nodes[i].id), INT2NUM(nodes[i].parent)));
    RB_GC_GUARD(lattice);
    return result;
}

void citri_init_race(VALUE citri) {
    VALUE mod = rb_define_module_under(citri, "Race");
    rb_define_singleton_method(mod, "draw", draw, 7);
    rb_define_singleton_method(mod, "tree", tree, 5);
}
