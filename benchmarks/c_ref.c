// Same contiguous history, one thread, double precision, caller-owned outputs.
#include <math.h>
#include <stddef.h>

int dupire(size_t n, const double *restrict x, double *restrict out,
           double theta, double slope, double phi, double dphi, double rho) {
    const double c = 1 - rho*rho, a = 0.5*theta*phi;
    const double b = a*phi*c, d = 0.5*theta*dphi;
    for (size_t i=0; i<n; ++i) {
        double k = x[i], p = phi*k + rho, root = sqrt(p*p+c);
        double inv = 1/root, h = rho + p*inv;
        double base = 0.5*(1 + rho*phi*k + root), iw = 1/(theta*base);
        double wk = a*h, wkk = b*inv*inv*inv, wt = (base + d*k*h)*slope;
        double u = 1 - 0.5*k*wk*iw;
        double g = u*u - 0.25*wk*wk*(iw+0.25) + 0.5*wkk;
        out[i] = wt > 0 ? sqrt(wt/g) : NAN;
    }
    for (size_t i=0; i<n; ++i)
        if (!isfinite(out[i]) || out[i]<=0) return 1;
    return 0;
}

int phoenix(size_t first, size_t last, size_t assets, size_t days, const double *restrict levels,
            double *restrict out) {
    const size_t starts = days - 252;
    for (size_t i=first; i<last; ++i) {
        const double *a = levels + i*days;
        const double *b = levels + ((i+1)%assets)*days;
        const double *c = levels + ((i+2)%assets)*days;
        for (size_t j=0; j<starts; ++j) {
            double ia=1/a[j], ib=1/b[j], ic=1/c[j], principal=1;
            int paid=0, hit=0;
            for (int m=1; m<=12; ++m) {
                size_t k=j+21*m;
                double w=fmin(fmin(a[k]*ia,b[k]*ib),c[k]*ic);
                if (w>=0.75) paid=m;
                hit |= w<0.65;
                if (w>=1) break;
                if (m==12 && hit) principal=w;
            }
            out[i*starts+j]=principal+0.01*paid;
        }
    }
    return 0;
}

#include <pthread.h>
#include <stdint.h>
#include <time.h>
#include <stdlib.h>

enum { WARM=64, RUNS=9 };
struct batch {
    size_t workers, waiting, generation, assets, days, block;
    int payoff;
    const double *input, *params;
    double *out;
    pthread_mutex_t lock;
    pthread_cond_t ready;
};
struct worker {
    struct batch *task;
    size_t first;
    int failed;
    uint64_t begin[RUNS],end[RUNS];
};

static uint64_t now_ns(void) {
    struct timespec ts;
#ifdef __APPLE__
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (uint64_t)ts.tv_sec*1000000000+ts.tv_nsec;
}

static void *execute(void *arg) {
    struct worker *w=arg;
    struct batch *b=w->task;
    size_t first=w->first, last=first+b->block;
    if (last>b->assets) last=b->assets;
    const double *p=b->params;
    for (int run=0;run<WARM+RUNS;++run) {
        pthread_mutex_lock(&b->lock);
        size_t gen=b->generation;
        if (++b->waiting==b->workers) {
            b->waiting=0;
            ++b->generation;
            pthread_cond_broadcast(&b->ready);
        } else {
            while (gen==b->generation) pthread_cond_wait(&b->ready,&b->lock);
        }
        pthread_mutex_unlock(&b->lock);
        uint64_t start=now_ns();
        if (b->payoff) {
            w->failed |= phoenix(first,last,b->assets,b->days,b->input,b->out);
        } else {
            size_t offset=first*(b->days-1);
            w->failed |= dupire((last-first)*(b->days-1),b->input+offset,b->out+offset,
                                 p[0],p[1],p[2],p[3],p[4]);
        }
        uint64_t stop=now_ns();
        if (run>=WARM) {
            w->begin[run-WARM]=start;
            w->end[run-WARM]=stop;
        }
    }
    return NULL;
}

int measure(int payoff, size_t assets, size_t days, size_t block,
            const double *input, const double *params, double *out, double *ms) {
    size_t n=(assets+block-1)/block;
    struct batch task={.workers=n,.assets=assets,.days=days,.block=block,
        .payoff=payoff,.input=input,.params=params,.out=out,
        .lock=PTHREAD_MUTEX_INITIALIZER,.ready=PTHREAD_COND_INITIALIZER};
    pthread_t threads[n];
    struct worker workers[n];
    for (size_t i=0;i<n;i++) {
        workers[i]=(struct worker){.task=&task,.first=i*block};
        if (pthread_create(&threads[i],NULL,execute,&workers[i])) abort();
    }
    int failed=0;
    for (size_t i=0;i<n;i++) {
        pthread_join(threads[i],NULL);
        failed|=workers[i].failed;
    }
    pthread_mutex_destroy(&task.lock);
    pthread_cond_destroy(&task.ready);
    for (int run=0;run<RUNS;run++) {
        uint64_t lo=UINT64_MAX,hi=0;
        for (size_t i=0;i<n;i++) {
            if (workers[i].begin[run]<lo) lo=workers[i].begin[run];
            if (workers[i].end[run]>hi) hi=workers[i].end[run];
        }
        ms[run]=(hi-lo)/1e6;
    }
    return failed;
}
