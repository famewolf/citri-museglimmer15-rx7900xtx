#pragma once
#include <stdint.h>

enum { CITRI_RACE_CANDIDATES = 64, CITRI_TREE_NODES = 15 };

typedef struct { uint32_t id; float logit; } CitriCandidate;
typedef struct { double chance; uint32_t id; int parent; } CitriNode;

/* The token that wins the race at a position, among the likeliest count of the
 * target's (the best first) that top_p and min_p leave. */
uint32_t citri_race_draw(const CitriCandidate *row, int count, double temperature, double top_p, double min_p,
                         uint64_t seed, uint64_t position);

/* The count tokens likeliest to be drawn from position on, as a tree: the
 * chance of each (with all before it), its id and its parent's row, 0 for the
 * anchor and i+1 for node i. lattice: the drafter's rows for depths positions,
 * of sixteen candidates and 256 scores. Returns how many there are. */
int citri_race_tree(const float *lattice, int depths, int count, double temperature, uint64_t seed, uint64_t position,
                    CitriNode *nodes);
