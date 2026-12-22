#ifndef QUADROTOR_RATE_CONTROLLER_H
#define QUADROTOR_RATE_CONTROLLER_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Rate Rate;
/* All vectors have three doubles; state has ten. Callers own valid buffers and
   must serialize calls on each instance. A destroyed handle must not be reused. */
int qr_version(void);
int qr_create(const double *, const double *, const double *, const double *, const double *, Rate **);
void qr_destroy(Rate *);
int qr_reset(Rate *);
int qr_get_state(const Rate *, double *);
int qr_set_state(Rate *, const double *);
int qr_update(Rate *, const double *, const double *, double, const double *, double *);
#ifdef __cplusplus
}
#endif
#endif
