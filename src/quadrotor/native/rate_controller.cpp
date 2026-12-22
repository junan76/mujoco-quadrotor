#include "rate_controller.h"
#include <algorithm>
#include <cmath>
#include <new>

struct Rate { double kp[3], ki[3], kd[3], limit[3], ilim[3], state[10]; };
extern "C" {
int qr_version() { return 1; }
int qr_create(const double *kp, const double *ki, const double *kd, const double *lim, const double *ilim, Rate **out) {
    if (!kp || !ki || !kd || !lim || !ilim || !out) return 1;
    for (int i=0;i<3;i++) if (!std::isfinite(kp[i]) || !std::isfinite(ki[i]) || !std::isfinite(kd[i]) || !std::isfinite(lim[i]) || !std::isfinite(ilim[i]) || kp[i]<0 || ki[i]<0 || kd[i]<0 || lim[i]<=0 || ilim[i]<=0) return 1;
    Rate *r = new (std::nothrow) Rate{}; if (!r) return 2;
    for (int i=0;i<3;i++) { r->kp[i]=kp[i]; r->ki[i]=ki[i]; r->kd[i]=kd[i]; r->limit[i]=lim[i]; r->ilim[i]=ilim[i]; }
    *out=r; return 0;
}
void qr_destroy(Rate *r) { delete r; }
int qr_reset(Rate *r) { if (!r) return 1; std::fill(r->state,r->state+10,0.); return 0; }
int qr_get_state(const Rate *r, double *out) { if (!r || !out) return 1; std::copy(r->state,r->state+10,out); return 0; }
int qr_set_state(Rate *r, const double *s) {
    if (!r || !s) return 1;
    for(int i=0;i<10;i++) if (!std::isfinite(s[i])) return 1;
    if (s[9]!=0. && s[9]!=1.) return 1;
    for(int i=0;i<3;i++) if (std::abs(s[i])>r->ilim[i] || std::abs(s[6+i])>r->limit[i]) return 1;
    std::copy(s,s+10,r->state); return 0;
}
int qr_update(Rate *r, const double *rates, const double *target, double dt, const double *residual, double *out) {
    if (!r || !rates || !target || !residual || !out || !std::isfinite(dt) || dt<=0) return 1;
    double next[10]; std::copy(r->state,r->state+10,next);
    for (int i=0;i<3;i++) {
        if (!std::isfinite(rates[i]) || !std::isfinite(target[i]) || !std::isfinite(residual[i])) return 1;
        double error=target[i]-rates[i], derivative=r->state[9] ? -(rates[i]-r->state[3+i])/dt : 0.;
        double delta=r->ki[i]*error*dt, sum=r->state[i]+delta;
        if (!std::isfinite(error) || !std::isfinite(derivative) || !std::isfinite(delta) || !std::isfinite(sum)) return 1;
        double candidate=std::clamp(sum,-r->ilim[i],r->ilim[i]);
        double p=r->kp[i]*error, d=r->kd[i]*derivative, raw=p+candidate+d, feedback=residual[i]*delta;
        if (!std::isfinite(p) || !std::isfinite(d) || !std::isfinite(raw) || !std::isfinite(feedback)) return 1;
        bool blocked=(raw>r->limit[i] && delta>0) || (raw < -r->limit[i] && delta<0) || feedback>1e-12;
        next[i]=blocked?r->state[i]:candidate;
        double value=p+next[i]+d; if (!std::isfinite(value)) return 1;
        next[6+i]=std::clamp(value,-r->limit[i],r->limit[i]); next[3+i]=rates[i];
    }
    next[9]=1.; std::copy(next,next+10,r->state); std::copy(next+6,next+9,out); return 0;
}
}
