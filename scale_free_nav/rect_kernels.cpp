// Opt-in, single-threaded kernels for axis-aligned rectangles in the ego frame.
// The Python implementation remains the reference for controls, time grids,
// motion uncertainty, clearance budgets and selection. All lengths are in L.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace {
using std::min;
using std::max;
constexpr double inf = std::numeric_limits<double>::infinity();

inline double clearance(double x, double y, const double* rect) {
    const double dx = std::abs(x - rect[0]) - rect[2];
    const double dy = std::abs(y - rect[1]) - rect[3];
    if (dx <= 0. || dy <= 0.) return max(dx, dy);
    return std::sqrt(dx*dx + dy*dy);
}

struct State { double x, y, yaw, v, w; };
struct Response { double end, integral; };

// Same saturated ramp, relaxation and Simpson quadrature as dynamics.py.
inline Response response(double u0, double target, double lag, double upper,
                         double lower, double duration) {
    const double error = target-u0;
    const double rate = error >= 0. ? upper : -lower;
    const double ramp = std::clamp(error/rate-lag, 0., duration);
    const double after = u0 + rate*ramp;
    const double tail = duration-ramp;
    const double frac = -std::expm1(-tail/lag);
    return {after + (target-after)*frac,
            (u0+after)*ramp/2 + target*tail + (after-target)*lag*frac};
}

inline void advance(State& s, const double* u, double dt, const double* drive) {
    const auto vm = response(s.v,u[0],drive[4],drive[1],drive[2],dt/2);
    const auto ve = response(vm.end,u[0],drive[4],drive[1],drive[2],dt/2);
    const auto wm = response(s.w,u[1],drive[5],drive[3],drive[3],dt/2);
    const auto we = response(wm.end,u[1],drive[5],drive[3],drive[3],dt/2);
    const double mid = s.yaw + drive[0]*wm.integral;
    const double end = mid + drive[0]*we.integral;
    s.x += dt/6*(s.v*std::cos(s.yaw)+4*vm.end*std::cos(mid)+ve.end*std::cos(end));
    s.y += dt/6*(s.v*std::sin(s.yaw)+4*vm.end*std::sin(mid)+ve.end*std::sin(end));
    s.yaw=end;
    s.v=ve.end;
    s.w=we.end;
}

struct Score { double gap=inf, soft=0., cushion=0.; };

inline void evaluate(Score& score, const State& state, const double* rect,
                     const double* rays, const double* vel, size_t count,
                     const double* params, bool dynamic, bool weight, double t) {
    const double c=std::cos(state.yaw), s=std::sin(state.yaw);
    double gap=inf, penalty=0., cushion=0.;
    const double safety=params[0], band=params[1];
    for (size_t j=0; j<count; ++j) {
        const double dx=rays[3*j]-state.x, dy=rays[3*j+1]-state.y;
        const double x=c*dx+s*dy, y=-s*dx+c*dy;
        const double d=clearance(x,y,rect);
        gap=min(gap,d-(safety+rays[3*j+2]));
        if (!dynamic || !weight) continue;
        const double vx=c*vel[3*j]+s*vel[3*j+1]-state.v;
        const double vy=-s*vel[3*j]+c*vel[3*j+1];
        const double closing=max(0.,-(x*vx+y*vy)/(std::sqrt(x*x+y*y)+1.e-6));
        const bool moving=vel[3*j+2]!=0.;
        const double stop=closing*closing*params[2];
        const double threshold=moving ? min(params[3]+stop,2.40) : min(band+.5*stop,.70);
        penalty=max(penalty,threshold-max(d-safety,0.));
        if (moving && t<=3.6) {
            const double protective=params[4]+min(.55,.25*closing*t+.06*(t*t));
            cushion=max(cushion,protective-max(d-safety,0.));
        }
    }
    score.gap=min(score.gap,gap);
    if (weight) {
        if (!dynamic) penalty=max(0.,band-max(gap,0.));
        score.soft += penalty*penalty;
        score.cushion += cushion*cushion;
    }
}
}  // namespace

// poses [substeps, commands, 3], times [substeps, commands],
// rays [points, 5] with current x, y, vx, vy, clearance.
extern "C" void sfn_field(const double* poses, const double* times,
                          const double* rect, const double* rays,
                          size_t steps, size_t n, size_t count, double* out) {
    std::fill(out,out+n,inf);
    for (size_t k=0; k<steps*n; ++k) {
        const double *p=poses+3*k;
        const double t=times[k], c=std::cos(p[2]), s=std::sin(p[2]);
        double best=out[k%n];
        for (size_t j=0; j<count; ++j) {
            const double *b=rays+5*j;
            const double dx=b[0]+t*b[2]-p[0], dy=b[1]+t*b[3]-p[1];
            best=min(best, clearance(c*dx+s*dy,-s*dx+c*dy,rect)-b[4]);
        }
        out[k%n]=best;
    }
}

// Only the repeated dynamics and point-distance operations go through this loop.
// schedule [steps,4] contains dt, elapsed, segment (-1 for terminal), soft flag.
// rays [steps, count,3] contains predicted x, y and dynamic padding at each step.
extern "C" void sfn_rollout(const double* rect, const double* drive,
                           const double* initial, const double* params,
                           const double* controls, const double* schedule,
                           const double* rays, const double* vel,
                           const double* backups, size_t n, size_t horizon,
                           size_t steps, size_t main_steps, size_t count,
                           size_t branches, int dynamic, double* result) {
    for (size_t i=0; i<n; ++i) {
        double *out=result+10*i;
        State state{0.,0.,0.,initial[0],initial[1]};
        Score score;
        const size_t mid=horizon>1 ? horizon/2-1 : 0;
        for (size_t t=0; t<main_steps; ++t) {
            const double* row=schedule+4*t;
            const size_t seg=static_cast<size_t>(row[2]);
            advance(state,controls+2*(i*horizon+seg),row[0],drive);
            if (seg==mid && row[3]) {
                out[5]=state.x;
                out[6]=state.y;
            }
            evaluate(score,state,rect,rays+3*t*count,vel,count,params,dynamic,row[3],row[1]);
        }
        double best=-inf;
        for (size_t b=0; b<branches; ++b) {
            State branch=state;
            Score backup;
            for (size_t t=main_steps; t<steps; ++t) {
                const double* row=schedule+4*t;
                advance(branch,backups+2*b,row[0],drive);
                evaluate(backup,branch,rect,rays+3*t*count,vel,count,params,dynamic,false,row[1]);
            }
            best=max(best,backup.gap);
        }
        out[0]=state.x; out[1]=state.y; out[2]=state.yaw; out[3]=state.v; out[4]=state.w;
        out[7]=min(score.gap,best);
        out[8]=score.soft;
        out[9]=score.cushion;
    }
}

extern "C" int sfn_astar(
    const uint8_t* blocked, const double* cell_cost,
    int G, int sx, int sy, int gx, int gy,
    int32_t* out_path, int max_out, double* out_cost) {
    const int N = G * G;
    if (sx == gx && sy == gy) {
        if (max_out >= 1) { out_path[0] = sx; out_path[1] = sy; }
        *out_cost = 0.0;
        return 1;
    }
    std::vector<double> g_score(N, inf);
    std::vector<int32_t> parent(N, -1);
    std::vector<uint8_t> closed(N, 0);

    using Node = std::pair<double, int>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
    const int s_idx = sx * G + sy;
    const int g_idx = gx * G + gy;
    auto heur = [gx, gy](int x, int y) {
        return std::hypot(double(gx - x), double(gy - y));
    };
    g_score[s_idx] = 0.0;
    double best_h = heur(sx, sy);
    int best_idx = s_idx;
    pq.push({best_h, s_idx});

    static const int dx[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    static const int dy[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    static const double dl[8] = {1., 1., 1., 1., 1.4142135623730951, 1.4142135623730951, 1.4142135623730951, 1.4142135623730951};

    while (!pq.empty()) {
        const int u = pq.top().second;
        pq.pop();
        if (closed[u]) continue;
        closed[u] = 1;
        if (u == g_idx) { best_idx = u; break; }
        const int ux = u / G, uy = u % G;
        const double h = heur(ux, uy);
        if (h < best_h) { best_h = h; best_idx = u; }
        const double ug = g_score[u];
        for (int k = 0; k < 8; ++k) {
            const int nx = ux + dx[k], ny = uy + dy[k];
            if (nx < 0 || nx >= G || ny < 0 || ny >= G) continue;
            const int v = nx * G + ny;
            if (closed[v] || blocked[v]) continue;
            const double ng = ug + dl[k] * cell_cost[v];
            if (ng < g_score[v]) {
                g_score[v] = ng;
                parent[v] = u;
                pq.push({ng + heur(nx, ny), v});
            }
        }
    }
    if (best_idx == s_idx) {
        *out_cost = inf;
        return 0;
    }
    std::vector<int> rev;
    for (int c = best_idx; c != -1; c = parent[c]) rev.push_back(c);
    const int L = static_cast<int>(rev.size());
    const int n_write = std::min(L, max_out);
    for (int i = 0; i < n_write; ++i) {
        const int idx = rev[L - 1 - i];
        out_path[2 * i] = idx / G;
        out_path[2 * i + 1] = idx % G;
    }
    *out_cost = g_score[best_idx];
    return n_write;
}
