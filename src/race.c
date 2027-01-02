/* Sampling as an exponential race, and draft trees that know its randomness.
 *
 * A request's seed fixes a unit exponential time E for every position and
 * token. The token at a position is the one with the least E/p, where p is its
 * probability: each token wins with probability p, independently at each
 * position, so the text has the model's distribution. The drafter can see the
 * same times before the target runs, so a draft can prefer the tokens that are
 * early in the race. The tree changes which tokens are verified, never which
 * are drawn. After "Zero Entropy Speculative Decoding" (arXiv 2612.25280). */
#include "race.h"
#include <float.h>
#include <math.h>

// SplitMix64's step and finalizer.
static uint64_t mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static uint64_t race_key(uint64_t seed, uint64_t position) { return mix(mix(seed) ^ position); }

static double race_time(uint64_t key, uint32_t id) {
    return -log(((mix(key ^ ((uint64_t)id << 32)) >> 12) + 0.5) * 0x1p-52);
}

uint32_t citri_race_draw(const CitriCandidate *row, int count, double temperature, double top_p, double min_p,
                         uint64_t seed, uint64_t position) {
    int best = 0;
    for (int k = 1; k < count; ++k)
        if (row[k].logit > row[best].logit) best = k;
    if (temperature == 0) return row[best].id;
    double peak = row[best].logit, sum = 0, covered = 0, first = DBL_MAX;
    double weights[CITRI_RACE_CANDIDATES];
    for (int k = 0; k < count; ++k) sum += weights[k] = exp((row[k].logit - peak) / temperature);
    uint64_t key = race_key(seed, position);
    for (int k = 0; k < count && weights[k] >= min_p; ++k) {
        double time = race_time(key, row[k].id) / weights[k];
        if (time < first) first = time, best = k;
        if ((covered += weights[k]) >= top_p * sum) break;
    }
    return row[best].id;
}

/* The chance that a candidate is the one the target draws, given its score by
 * the drafter and its time: the softmax of A*score + B*temperature*log(1/E)
 * over the sixteen candidates. This follows from taking the target's scores for
 * the drafter's times A/B plus Gumbel noise of scale 1/B (DICE, arXiv
 * 2611.27891). A also corrects a drafter that is too sure, or not sure enough,
 * and B is how far its scores can be trusted to tell who wins the race. Fitted
 * by maximum likelihood to 36,000 tokens that INT4 wrote in 131 replies: agent
 * sessions, chat in ten languages and code, at temperatures 1 and 0.7. The
 * chances are for comparing tokens: past the first position they are too high
 * (of the tokens given 64%, 52% are the target's). */
static const double A = 0.81, B = 0.59;

typedef struct {
    double chance[16]; // the best first
    int candidate[16];
} Siblings;

static void siblings(Siblings *s, const float *row, int predecessor, double temperature, uint64_t key) {
    const float *scores = row + 16 * (1 + predecessor);
    double z[16], top = -DBL_MAX, sum = 0;
    for (int k = 0; k < 16; ++k) {
        z[k] = A * scores[k];
        if (temperature > 0) z[k] -= B * temperature * log(race_time(key, (uint32_t)row[k]));
        top = fmax(top, z[k]);
    }
    for (int k = 0; k < 16; ++k) sum += z[k] = exp(z[k] - top);
    for (int k = 0; k < 16; ++k) {
        int at = k;
        for (; at > 0 && s->chance[at-1] < z[k] / sum; --at)
            s->chance[at] = s->chance[at-1], s->candidate[at] = s->candidate[at-1];
        s->chance[at] = z[k] / sum, s->candidate[at] = k;
    }
}

int citri_race_tree(const float *lattice, int depths, int count, double temperature, uint64_t seed, uint64_t position,
                    CitriNode *nodes) {
    // For each row of the tree, its children, how many of them it has, and what it is.
    static _Thread_local Siblings children[CITRI_TREE_NODES + 1];
    int taken[CITRI_TREE_NODES + 1] = {0}, depth[CITRI_TREE_NODES + 1] = {0};
    double chance[CITRI_TREE_NODES + 1] = {1};
    siblings(&children[0], lattice, 0, temperature, race_key(seed, position));
    int n = 0;
    while (n < count) {
        int row = -1;
        double best = -1;
        for (int r = 0; r <= n; ++r) {
            if (depth[r] == depths || taken[r] == 16) continue;
            double c = chance[r] * children[r].chance[taken[r]];
            if (c > best) best = c, row = r;
        }
        if (row < 0) break;
        const Siblings *s = &children[row];
        int k = taken[row]++, candidate = s->candidate[k], d = depth[row];
        nodes[n++] = (CitriNode){best, (uint32_t)lattice[272 * d + candidate], row};
        chance[n] = best;
        depth[n] = d + 1;
        if (d + 1 < depths)
            siblings(&children[n], lattice + 272 * (d + 1), candidate, temperature, race_key(seed, position + d + 1));
    }
    return n;
}
