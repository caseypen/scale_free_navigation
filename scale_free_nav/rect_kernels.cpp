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

inline double conformal_extra(double t, const double* conf) {
    const double dyn_const = conf[0];
    const double conf_q = conf[1];
    if (dyn_const <= 0. && conf_q <= 0.) return 0.;
    double te = t + conf[2];
    if (conf[4] > 0. && te > conf[4]) te = conf[4];
    double r_conf = 0.5 * conf_q * te * (te + conf[3]);
    if (conf[5] > 0. && r_conf > conf[5]) r_conf = conf[5];
    return dyn_const + r_conf;
}

inline double axis_stop_time(double speed, double rate, double lag, double tol) {
    const double spd = std::abs(speed);
    const double tr = rate * lag;
    const double ramp = max(spd - max(tr, tol), 0.) / rate;
    const double tail = lag * std::log(max(min(spd, tr), tol) / tol);
    return ramp + tail;
}

inline void box_point_terms(double px, double py, const double* rect,
                            double& signed_dist, double& nx, double& ny,
                            double& rx, double& ry) {
    const double cx = rect[0], cy = rect[1], hx = rect[2], hy = rect[3];
    const double rel_x = px - cx, rel_y = py - cy;
    const double cl_x = std::clamp(rel_x, -hx, hx);
    const double cl_y = std::clamp(rel_y, -hy, hy);
    const double df_x = rel_x - cl_x, df_y = rel_y - cl_y;
    const double ext_d = std::hypot(df_x, df_y);
    if (ext_d > 1e-12) {
        signed_dist = ext_d;
        nx = df_x / ext_d;
        ny = df_y / ext_d;
        rx = cx + cl_x;
        ry = cy + cl_y;
    } else {
        const double dx = hx - std::abs(rel_x);
        const double dy = hy - std::abs(rel_y);
        if (dx <= dy) {
            const double sx = (rel_x >= 0.) ? 1. : -1.;
            signed_dist = -dx;
            nx = sx;
            ny = 0.;
            rx = cx + sx * hx;
            ry = py;
        } else {
            const double sy = (rel_y >= 0.) ? 1. : -1.;
            signed_dist = -dy;
            nx = 0.;
            ny = sy;
            rx = px;
            ry = cy + sy * hy;
        }
    }
}

inline void project_kinematic_2d(double& v, double& w, double min_v,
                                 bool wheel_coupled, double ack_kappa) {
    v = std::clamp(v, min_v, 1.);
    w = std::clamp(w, -1., 1.);
    if (wheel_coupled) {
        const double av = std::abs(v), aw = std::abs(w);
        if (av + aw > 1.) {
            const double tau = 0.5 * (av + aw - 1.);
            const double nv = max(av - tau, 0.);
            const double nw = max(aw - tau, 0.);
            v = std::clamp((v < 0. ? -nv : (v > 0. ? nv : 0.)), min_v, 1.);
            w = (w < 0. ? -nw : (w > 0. ? nw : 0.));
        }
    }
    if (ack_kappa > 0.) {
        const double av = std::abs(v), aw = std::abs(w);
        if (aw > ack_kappa * av) {
            const double sv = (v >= 0.) ? 1. : -1.;
            const double sw = (w >= 0.) ? 1. : -1.;
            const double tp = max(0., (sv * v + ack_kappa * sw * w) / (1. + ack_kappa * ack_kappa));
            const double vn = std::clamp(sv * tp, min_v, 1.);
            const double wn = std::clamp(sw * ack_kappa * std::abs(vn), -1., 1.);
            v = vn;
            w = wn;
        }
    }
}

inline void hocbf_v_safe(double av, double aw, double h, const double* drive,
                         double dt_hold, double safety_scale,
                         double& v_safe, double& gamma_eff) {
    const double mav = std::abs(av), maw = std::abs(aw);
    const double d_m = max((mav * drive[2] + maw * drive[3]) * safety_scale, 1e-6);
    const double tau_m = (mav * drive[4] + maw * drive[5]) / (mav + maw + 1e-8);
    const double dt_h = max(0., dt_hold);
    const double tau_tot = max(tau_m + dt_h, 1e-6);
    const double h_tr = d_m * tau_m * tau_tot;
    if (h > h_tr) {
        const double disc = max(0., (d_m * dt_h) * (d_m * dt_h) + d_m * (2. * h - d_m * tau_m * tau_m));
        v_safe = -d_m * dt_h + std::sqrt(disc);
    } else {
        v_safe = h / tau_tot;
    }
    gamma_eff = (std::abs(h) > 1e-6) ? (v_safe / h) : (1. / tau_tot);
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

struct Score { double gap=inf, phys_gap=inf, soft=0., cushion=0.; };

inline void evaluate(Score& score, const State& state, const double* rect,
                     const double* rays, const double* vel, size_t count,
                     const double* params, bool dynamic, bool weight, double t) {
    const double c=std::cos(state.yaw), s=std::sin(state.yaw);
    double gap=inf, phys_gap=inf, penalty=0., cushion=0.;
    const double safety=params[0], band=params[1];
    for (size_t j=0; j<count; ++j) {
        const double dx=rays[3*j]-state.x, dy=rays[3*j+1]-state.y;
        const double x=c*dx+s*dy, y=-s*dx+c*dy;
        const double d=clearance(x,y,rect);
        gap=min(gap,d-(safety+rays[3*j+2]));
        phys_gap=min(phys_gap,d-safety);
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
    score.phys_gap=min(score.phys_gap,phys_gap);
    if (weight) {
        if (!dynamic) penalty=max(0.,band-max(gap,0.));
        score.soft += penalty*penalty;
        score.cushion += cushion*cushion;
    }
}
}  // namespace

// poses [substeps, commands, 3], times [substeps, commands],
// rays [points, 6] with current x, y, vx, vy, clearance, is_dyn (0 or 1).
// conf_params [6]: dyn_const, conf_q, obs_age, dt_ref, t_cap (<=0: none), r_cap (<=0: none).
// out_dyn may be nullptr when dynamic-only separation is not requested.
extern "C" void sfn_field(const double* poses, const double* times,
                          const double* rect, const double* rays,
                          const double* conf_params,
                          size_t steps, size_t n, size_t count,
                          double* out, double* out_dyn) {
    const double dyn_const = conf_params[0];
    const double conf_q = conf_params[1];
    const double obs_age = conf_params[2];
    const double dt_ref = conf_params[3];
    const double t_cap = conf_params[4];
    const double r_cap = conf_params[5];
    const bool want_dyn = (out_dyn != nullptr);
    std::fill(out, out + n, inf);
    if (want_dyn) std::fill(out_dyn, out_dyn + n, inf);
    for (size_t k = 0; k < steps * n; ++k) {
        const double* p = poses + 3 * k;
        const double t = times[k];
        const double c = std::cos(p[2]), s = std::sin(p[2]);
        double te = t + obs_age;
        if (t_cap > 0. && te > t_cap) te = t_cap;
        double r_conf = 0.5 * conf_q * te * (te + dt_ref);
        if (r_cap > 0. && r_conf > r_cap) r_conf = r_cap;
        const double dyn_extra = dyn_const + r_conf;
        double best = out[k % n];
        double best_dyn = want_dyn ? out_dyn[k % n] : inf;
        for (size_t j = 0; j < count; ++j) {
            const double* b = rays + 6 * j;
            const double dx = b[0] + t * b[2] - p[0];
            const double dy = b[1] + t * b[3] - p[1];
            const bool is_d = (b[5] > 0.5);
            const double m = clearance(c * dx + s * dy, -s * dx + c * dy, rect)
                             - b[4] - (is_d ? dyn_extra : 0.);
            best = min(best, m);
            if (want_dyn && is_d) best_dyn = min(best_dyn, m);
        }
        out[k % n] = best;
        if (want_dyn) out_dyn[k % n] = best_dyn;
    }
}

inline void project_rollout_cmd(
    double* u_cmd, const State& st, const double* rect, const double* drive,
    const double* rays_sub, const double* vel, size_t count,
    double safety, double dt_sub, double dt_seg,
    double min_v, double hocbf_scale, double cbf_margin,
    double w_v, double w_w, double circumradius,
    std::vector<double>& a0_buf, std::vector<double>& a1_buf,
    std::vector<double>& b_buf, std::vector<double>& m_buf,
    std::vector<size_t>& ord_buf) {
    if (count == 0) return;
    const double c = std::cos(st.yaw), s = std::sin(st.yaw);
    const double ell_body = 0.5 * circumradius;
    const double v_fwd = max(st.v, 0.);
    const double l_look = ell_body + v_fwd * (0.5 * drive[4] + v_fwd / (2.5 * drive[2]));
    double u0 = u_cmd[0], u1 = u_cmd[1];
    project_kinematic_2d(u0, u1, min_v, false, -1.);

    double min_m0 = inf;
    for (size_t j = 0; j < count; ++j) {
        const double vx_w = vel[3 * j], vy_w = vel[3 * j + 1];
        // Back-shift ray from end of substep 0 to start of segment
        const double px_w = rays_sub[3 * j] - dt_sub * vx_w;
        const double py_w = rays_sub[3 * j + 1] - dt_sub * vy_w;
        const double dx = px_w - st.x, dy = py_w - st.y;
        const double lx = c * dx + s * dy;
        const double ly = -s * dx + c * dy;
        const double lvx = c * vx_w + s * vy_w;
        const double lvy = -s * vx_w + c * vy_w;

        double sd, nx, ny, rx, ry;
        box_point_terms(lx, ly, rect, sd, nx, ny, rx, ry);
        const double eff_clr = sd - (safety + rays_sub[3 * j + 2]);
        const double a0 = -nx;
        const double a1_raw = drive[0] * (nx * ry - ny * rx);
        const double v_obs_r = nx * lvx + ny * lvy;

        double as1 = a1_raw;
        if (a0 < -0.5 && lx > 0. && v_fwd > 0.05) {
            const double rn = std::hypot(lx, ly) + 1e-6;
            as1 = -drive[0] * l_look * (ly / rn);
        }
        double vs, ge;
        hocbf_v_safe(a0, a1_raw, eff_clr, drive, dt_seg, hocbf_scale, vs, ge);
        const double bm = v_obs_r + vs - cbf_margin;
        const double m0 = a0 * u0 + as1 * u1 + bm;
        a0_buf[j] = a0;
        a1_buf[j] = as1;
        b_buf[j] = bm;
        m_buf[j] = m0;
        if (m0 < min_m0) min_m0 = m0;
    }
    if (min_m0 >= 0.) {
        u_cmd[0] = u0;
        u_cmd[1] = u1;
        return;
    }

    constexpr size_t K_LIM = 4;
    constexpr int N_IT = 3;
    size_t n_c = count;
    for (size_t j = 0; j < count; ++j) ord_buf[j] = j;
    if (count > K_LIM) {
        std::stable_sort(ord_buf.begin(), ord_buf.end(), [&](size_t a, size_t b) {
            return m_buf[a] < m_buf[b];
        });
        n_c = K_LIM;
    }
    const double inv_w0 = 1. / w_v, inv_w1 = 1. / w_w;
    const double u_orig0 = u0, u_orig1 = u1;
    double inc_h0[K_LIM], inc_h1[K_LIM];
    for (size_t m = 0; m < n_c; ++m) { inc_h0[m] = 0.; inc_h1[m] = 0.; }
    double inc_u0 = 0., inc_u1 = 0.;

    for (int it = 0; it < N_IT; ++it) {
        for (size_t m = 0; m < n_c; ++m) {
            const size_t j = ord_buf[m];
            const double y0 = u0 + inc_h0[m];
            const double y1 = u1 + inc_h1[m];
            const double a0 = a0_buf[j], a1 = a1_buf[j];
            const double val = a0 * y0 + a1 * y1 + b_buf[j];
            double un0 = y0, un1 = y1;
            if (val < 0.) {
                const double den = a0 * a0 * inv_w0 + a1 * a1 * inv_w1 + 1e-9;
                const double step = val / den;
                un0 = y0 - step * (inv_w0 * a0);
                un1 = y1 - step * (inv_w1 * a1);
            }
            inc_h0[m] = y0 - un0;
            inc_h1[m] = y1 - un1;
            u0 = un0;
            u1 = un1;
        }
        const double yb0 = u0 + inc_u0, yb1 = u1 + inc_u1;
        double un0 = yb0, un1 = yb1;
        project_kinematic_2d(un0, un1, min_v, false, -1.);
        inc_u0 = yb0 - un0;
        inc_u1 = yb1 - un1;
        u0 = un0;
        u1 = un1;
    }
    const double sh = std::hypot(u0 - u_orig0, u1 - u_orig1);
    if (sh > 0.90) {
        const double sc = 0.90 / sh;
        u0 = u_orig0 + sc * (u0 - u_orig0);
        u1 = u_orig1 + sc * (u1 - u_orig1);
        project_kinematic_2d(u0, u1, min_v, false, -1.);
    }
    u_cmd[0] = u0;
    u_cmd[1] = u1;
}

// Only the repeated dynamics and point-distance operations go through this loop.
// schedule [steps,4] contains dt, elapsed, segment (-1 for terminal), soft flag.
// rays [steps, count,3] contains predicted x, y and dynamic padding at each step.
// proj_cfg [8] (optional, nullptr = unprojected):
//   [0] n_keep, [1] proj_horizon, [2] min_v, [3] hocbf_scale, [4] cbf_margin,
//   [5] w_v, [6] w_w, [7] circumradius.
extern "C" void sfn_rollout(const double* rect, const double* drive,
                           const double* initial, const double* params,
                           double* controls, const double* schedule,
                           const double* rays, const double* vel,
                           const double* backups, size_t n, size_t horizon,
                           size_t steps, size_t main_steps, size_t count,
                           size_t branches, int dynamic,
                           const double* proj_cfg, double* result) {
    const bool do_proj = (proj_cfg != nullptr);
    const size_t n_keep = do_proj ? static_cast<size_t>(proj_cfg[0]) : n;
    const size_t proj_h = do_proj ? static_cast<size_t>(proj_cfg[1]) : 0;
    std::vector<double> seg_dts;
    std::vector<double> a0_buf, a1_buf, b_buf, m_buf;
    std::vector<size_t> ord_buf;
    if (do_proj && n_keep < n && proj_h > 0 && count > 0) {
        seg_dts.assign(horizon, 0.);
        for (size_t t = 0; t < main_steps; ++t) {
            const size_t sg = static_cast<size_t>(schedule[4 * t + 2]);
            if (sg < horizon) seg_dts[sg] += schedule[4 * t];
        }
        a0_buf.resize(count);
        a1_buf.resize(count);
        b_buf.resize(count);
        m_buf.resize(count);
        ord_buf.resize(count);
    }

    for (size_t i=0; i<n; ++i) {
        double *out=result+11*i;
        State state{0.,0.,0.,initial[0],initial[1]};
        Score score;
        const size_t mid=horizon>1 ? horizon/2-1 : 0;
        size_t last_seg = horizon + 1;
        for (size_t t=0; t<main_steps; ++t) {
            const double* row=schedule+4*t;
            const size_t seg=static_cast<size_t>(row[2]);
            double* u_ptr = controls + 2 * (i * horizon + seg);
            if (do_proj && i >= n_keep && seg < proj_h && seg != last_seg && count > 0) {
                project_rollout_cmd(
                    u_ptr, state, rect, drive, rays + 3 * t * count, vel, count,
                    params[0], row[0], seg_dts[seg],
                    proj_cfg[2], proj_cfg[3], proj_cfg[4], proj_cfg[5], proj_cfg[6], proj_cfg[7],
                    a0_buf, a1_buf, b_buf, m_buf, ord_buf);
            }
            last_seg = seg;
            advance(state, u_ptr, row[0], drive);
            if (seg==mid && row[3]) {
                out[5]=state.x;
                out[6]=state.y;
            }
            evaluate(score,state,rect,rays+3*t*count,vel,count,params,dynamic,row[3],row[1]);
        }
        double best=-inf, best_phys=-inf;
        for (size_t b=0; b<branches; ++b) {
            State branch=state;
            Score backup;
            for (size_t t=main_steps; t<steps; ++t) {
                const double* row=schedule+4*t;
                advance(branch,backups+2*b,row[0],drive);
                evaluate(backup,branch,rect,rays+3*t*count,vel,count,params,dynamic,false,row[1]);
            }
            best=max(best,backup.gap);
            best_phys=max(best_phys,backup.phys_gap);
        }
        out[0]=state.x; out[1]=state.y; out[2]=state.yaw; out[3]=state.v; out[4]=state.w;
        out[7]=min(score.gap,best);
        out[8]=score.soft;
        out[9]=score.cushion;
        out[10]=min(score.phys_gap,best_phys);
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

// Collaborative HOCBF-projected backup rollout for R rescued candidate pixels.
// Strictly preserves unmodified intent [0, T_H] clearances (intent_clr / intent_dyn_clr).
// proj_params[15]:
//   [0] horizon, [1] dt_bak, [2] stop_tol, [3] terminal_hold, [4] min_v,
//   [5] wheel_coupled (>0.5), [6] ackermann_kappa (<=0: none),
//   [7] gain_v, [8] gain_w, [9] proj_cbf_rate (<0: "hocbf", >=0: fixed scalar),
//   [10] hocbf_scale, [11] cbf_margin, [12] w_v, [13] w_w, [14] circumradius.
// out_meta[2*R]: [max_dt_sub, t_total] per trajectory.
extern "C" void sfn_proj_backup(
    const double* rect, const double* drive,
    const double* intent_end, const double* intent_clr, const double* intent_dyn_clr,
    const double* rays, const double* conf_params, const double* proj_params,
    size_t R, size_t M, size_t proj_steps, size_t steps_per_phase,
    double* out_clr, double* out_dyn, double* out_meta) {
    const double horizon = proj_params[0];
    const double dt_b = proj_params[1];
    const double stop_tol = proj_params[2];
    const double terminal_hold = proj_params[3];
    const double min_v = proj_params[4];
    const bool wheel_coupled = (proj_params[5] > 0.5);
    const double ack_kappa = proj_params[6];
    const double gain_v = proj_params[7];
    const double gain_w = proj_params[8];
    const double proj_cbf_rate = proj_params[9];
    const bool use_hocbf = (proj_cbf_rate < 0.);
    const double hocbf_scale = proj_params[10];
    const double cbf_margin = proj_params[11];
    const double inv_w0 = 1. / proj_params[12];
    const double inv_w1 = 1. / proj_params[13];
    const double ell_body = 0.5 * proj_params[14];
    const double dwell_look = min(max(0., terminal_hold), 0.40);
    const bool want_dyn = (out_dyn != nullptr);

    std::vector<double> a_steer0(M), a_steer1(M), b0_arr(M), g_arr(M);
    std::vector<size_t> order(M);
    constexpr size_t K_LIM = 6;
    constexpr int N_IT = 4;
    double inc_h0[K_LIM], inc_h1[K_LIM];

    auto eval_step = [&](const State& st, double t_now, double& b_clr, double& b_dyn) {
        const double c = std::cos(st.yaw), s = std::sin(st.yaw);
        const double dyn_extra = conformal_extra(t_now, conf_params);
        for (size_t j = 0; j < M; ++j) {
            const double* b = rays + 6 * j;
            const double dx = b[0] + t_now * b[2] - st.x;
            const double dy = b[1] + t_now * b[3] - st.y;
            const bool is_d = (b[5] > 0.5);
            const double m = clearance(c * dx + s * dy, -s * dx + c * dy, rect)
                             - b[4] - (is_d ? dyn_extra : 0.);
            b_clr = min(b_clr, m);
            if (want_dyn && is_d) b_dyn = min(b_dyn, m);
        }
    };

    for (size_t r = 0; r < R; ++r) {
        State st{
            intent_end[5 * r + 0], intent_end[5 * r + 1], intent_end[5 * r + 2],
            intent_end[5 * r + 3], intent_end[5 * r + 4],
        };
        double best_clr = intent_clr[r];
        double best_dyn = (want_dyn && intent_dyn_clr != nullptr) ? intent_dyn_clr[r] : inf;
        double max_dt = horizon / static_cast<double>(steps_per_phase);
        double t_cur = horizon;

        for (size_t k = 0; k < proj_steps; ++k) {
            double u0 = (min_v > 0.) ? min_v : 0.;
            double u1 = 0.;
            if (M > 0) {
                const double c = std::cos(st.yaw), s = std::sin(st.yaw);
                const double dyn_pad = conformal_extra(t_cur + dt_b, conf_params);
                const double v_fwd = max(st.v, 0.);
                const double l_look = ell_body + v_fwd * (0.5 * drive[4] + v_fwd / (2.5 * drive[2]));

                // Exact saturated actuator responses over dt_b for u = 0, +gain, -gain
                const auto r0v = response(st.v, 0., drive[4], drive[1], drive[2], dt_b);
                const auto r0w = response(st.w, 0., drive[5], drive[3], drive[3], dt_b);
                const auto rpv = response(st.v, gain_v, drive[4], drive[1], drive[2], dt_b);
                const auto rpw = response(st.w, gain_w, drive[5], drive[3], drive[3], dt_b);
                const auto rnv = response(st.v, -gain_v, drive[4], drive[1], drive[2], dt_b);
                const auto rnw = response(st.w, -gain_w, drive[5], drive[3], drive[3], dt_b);

                const double v1_0 = r0v.end, w1_0 = r0w.end;
                const double vavg_0 = r0v.integral / dt_b, wavg_0 = r0w.integral / dt_b;
                const double g1p0 = max(rpv.end - v1_0, 0.), g1p1 = max(rpw.end - w1_0, 0.);
                const double g1n0 = max(v1_0 - rnv.end, 0.), g1n1 = max(w1_0 - rnw.end, 0.);
                const double gap0 = max((rpv.integral - r0v.integral) / dt_b, 0.);
                const double gap1 = max((rpw.integral - r0w.integral) / dt_b, 0.);
                const double gan0 = max((r0v.integral - rnv.integral) / dt_b, 0.);
                const double gan1 = max((r0w.integral - rnw.integral) / dt_b, 0.);

                double min_b0 = inf;
                for (size_t j = 0; j < M; ++j) {
                    const double* b = rays + 6 * j;
                    const double dx = b[0] + t_cur * b[2] - st.x;
                    const double dy = b[1] + t_cur * b[3] - st.y;
                    const double lx = c * dx + s * dy;
                    const double ly = -s * dx + c * dy;
                    const double lvx = c * b[2] + s * b[3];
                    const double lvy = -s * b[2] + c * b[3];
                    double sd, nx, ny, rx, ry;
                    box_point_terms(lx, ly, rect, sd, nx, ny, rx, ry);
                    const bool is_d = (b[5] > 0.5);
                    const double eff_clr = sd - b[4] - (is_d ? dyn_pad : 0.);
                    const double a0 = -nx;
                    const double a1 = drive[0] * (nx * ry - ny * rx);
                    const double v_obs_r = nx * lvx + ny * lvy;

                    double as1 = a1;
                    const double rn = std::hypot(lx, ly) + 1e-6;
                    const double ey = ly / rn;
                    if (a0 < -0.5 && lx > 0. && v_fwd > 0.05) {
                        as1 = -drive[0] * l_look * ey;
                    }
                    if (a0 > 0.4 && v_obs_r < -0.1) {
                        const double eys = (ly >= 0.) ? 1. : -1.;
                        as1 = -drive[0] * max(ell_body, 0.35) * max(std::abs(ey), 0.40) * eys;
                    }
                    a_steer0[j] = a0;
                    a_steer1[j] = as1;

                    const double h_after_0 = eff_clr
                        + dt_b * (a0 * vavg_0 + a1 * wavg_0 + v_obs_r)
                        + min(v_obs_r, 0.) * dwell_look;
                    double vs, ge;
                    if (use_hocbf) {
                        hocbf_v_safe(a0, a1, h_after_0, drive, 0.5 * dt_b, hocbf_scale, vs, ge);
                        ge = std::clamp(ge, 0.25, 8.0);
                    } else {
                        ge = proj_cbf_rate;
                        vs = ge * h_after_0;
                    }
                    const double bm = a0 * v1_0 + a1 * w1_0 + v_obs_r + vs - cbf_margin;
                    b0_arr[j] = bm;
                    g_arr[j] = ge * dt_b;
                    if (bm < min_b0) min_b0 = bm;
                }

                if (min_b0 < 0.) {
                    size_t n_c = M;
                    if (M > K_LIM) {
                        for (size_t j = 0; j < M; ++j) order[j] = j;
                        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                            return b0_arr[a] < b0_arr[b];
                        });
                        n_c = K_LIM;
                    } else {
                        for (size_t j = 0; j < M; ++j) order[j] = j;
                    }
                    for (size_t m = 0; m < n_c; ++m) { inc_h0[m] = 0.; inc_h1[m] = 0.; }
                    double inc_u0 = 0., inc_u1 = 0.;
                    for (int it = 0; it < N_IT; ++it) {
                        for (size_t m = 0; m < n_c; ++m) {
                            const size_t j = order[m];
                            const double y0 = u0 + inc_h0[m];
                            const double y1 = u1 + inc_h1[m];
                            const double a0 = a_steer0[j], a1 = a_steer1[j];
                            const double gm = g_arr[j];
                            const double s0 = (y0 >= 0.) ? (g1p0 + gm * gap0) : (g1n0 + gm * gan0);
                            const double s1 = (y1 >= 0.) ? (g1p1 + gm * gap1) : (g1n1 + gm * gan1);
                            const double val = b0_arr[j] + a0 * s0 * y0 + a1 * s1 * y1;
                            double un0 = y0, un1 = y1;
                            if (val < 0.) {
                                const bool up0 = (y0 > 1e-12) || (std::abs(y0) <= 1e-12 && a0 > 0.);
                                const bool up1 = (y1 > 1e-12) || (std::abs(y1) <= 1e-12 && a1 > 0.);
                                const double ae0 = a0 * (up0 ? (g1p0 + gm * gap0) : (g1n0 + gm * gan0));
                                const double ae1 = a1 * (up1 ? (g1p1 + gm * gap1) : (g1n1 + gm * gan1));
                                const double den = ae0 * ae0 * inv_w0 + ae1 * ae1 * inv_w1 + 1e-9;
                                const double step = val / den;
                                un0 = y0 - step * (inv_w0 * ae0);
                                un1 = y1 - step * (inv_w1 * ae1);
                            }
                            inc_h0[m] = y0 - un0;
                            inc_h1[m] = y1 - un1;
                            u0 = un0;
                            u1 = un1;
                        }
                        const double yb0 = u0 + inc_u0, yb1 = u1 + inc_u1;
                        double un0 = yb0, un1 = yb1;
                        project_kinematic_2d(un0, un1, min_v, wheel_coupled, ack_kappa);
                        inc_u0 = yb0 - un0;
                        inc_u1 = yb1 - un1;
                        u0 = un0;
                        u1 = un1;
                    }
                }
            }

            const double eff_u[2] = {u0 * gain_v, u1 * gain_w};
            const double dt_sub = 0.5 * dt_b;
            max_dt = max(max_dt, dt_sub);
            for (int sk = 0; sk < 2; ++sk) {
                advance(st, eff_u, dt_sub, drive);
                t_cur += dt_sub;
                eval_step(st, t_cur, best_clr, best_dyn);
            }
        }

        // Exact zero-command stopping phase
        const double lin_rate = (st.v >= 0.) ? drive[2] : drive[1];
        const double rem_stop = max(
            axis_stop_time(st.v, lin_rate, drive[4], stop_tol),
            axis_stop_time(st.w, drive[3], drive[5], stop_tol));
        const double zero_u[2] = {0., 0.};
        const double dt_rem = rem_stop / static_cast<double>(steps_per_phase);
        max_dt = max(max_dt, dt_rem);
        for (size_t s_i = 0; s_i < steps_per_phase; ++s_i) {
            advance(st, zero_u, dt_rem, drive);
            t_cur += dt_rem;
            eval_step(st, t_cur, best_clr, best_dyn);
        }

        // Optional terminal dwell phase
        if (terminal_hold > 0.) {
            const double dt_dw = terminal_hold / static_cast<double>(steps_per_phase);
            max_dt = max(max_dt, dt_dw);
            for (size_t s_i = 0; s_i < steps_per_phase; ++s_i) {
                advance(st, zero_u, dt_dw, drive);
                t_cur += dt_dw;
                eval_step(st, t_cur, best_clr, best_dyn);
            }
        }

        out_clr[r] = best_clr;
        if (want_dyn) out_dyn[r] = best_dyn;
        out_meta[2 * r + 0] = max_dt;
        out_meta[2 * r + 1] = t_cur;
    }
}
