/*
 * libnvtnpu.so — small C API over the NT98800 vendor_npu runtime, for Python (ctypes).
 *
 *   nn_open(model.bin)                    load a Novaic compiler.V30 model, allocate its buffers
 *   nn_yolo26(h, nv12, ...)               YOLO26 (cut to class logits + boxes, see cut_yolo26_nvt.py):
 *                                         NPU + the same fast raw-domain post-process as yolo26_npu.c
 *                                         -> rows of x1 y1 x2 y2 conf cls in model-input pixels
 *   nn_run(h, input) + nn_out_float(h,i)  any model: run, then read output i dequantised to float
 *
 * One handle = one network; calls on a handle are serialised by its mutex, so several Python threads
 * (one per camera) can share it. ctypes releases the GIL during the call.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include "hdal.h"
#include "vendor_npu.h"
#include "vendor_npu_mem.h"

extern void *vendor_ai_cpu1_get_engine(void);
extern HD_RESULT vendor_ai_cpu_util_fixed2float(VOID *in_data, HD_VIDEO_PXLFMT in_fmt, FLOAT *out_data,
                                                FLOAT out_scale_ratio, INT32 data_size, INT32 zero_point);

#define MAX_OUT 8
#define MAX_CAND 8192

typedef struct { unsigned long pa; void *va; size_t size; } MEM;
typedef struct { float x1, y1, x2, y2, conf; int cls; } DET;

typedef struct {
	const unsigned char *base;
	size_t cstride, estride;
	int bits, is_signed;
	float a, b;              /* float = a * raw + b */
} QT;

typedef struct {
	pthread_mutex_t mx;
	UINT32 pid;
	VENDOR_NPU_NET_INFO ni;
	MEM model, ronly, work, in, out[MAX_OUT];
	VENDOR_NPU_BUF ib, ob[MAX_OUT];
	QT q[MAX_OUT];
	int W, H, C, yuv, nout, opened;
	size_t in_size;
	/* yolo26 */
	int oi_cls, oi_box, nc, n;
	float *ax, *ay, *as;
	DET cand[MAX_CAND];
} NN;

static pthread_mutex_t g_init_mx = PTHREAD_MUTEX_INITIALIZER;
static int g_init = 0;

static int mem_alloc(MEM *m, const char *name, size_t size)
{
	char nm[24]; snprintf(nm, sizeof nm, "%s", name);
	if (vendor_npu_mem_alloc_pa(nm, &m->pa, &m->va, size) != HD_OK) {
		fprintf(stderr, "[nvtnpu] alloc %s (%zu) failed\n", name, size);
		return -1;
	}
	m->size = size;
	return 0;
}
static void mem_free(MEM *m) { if (m->va) vendor_npu_mem_free_pa(m->pa, m->va); m->va = NULL; }

static void q_init(QT *q, const VENDOR_NPU_BUF *o, void *base)
{
	int len = o->buf_info.dim[AI_DIM_W] * o->buf_info.dim[AI_DIM_H];
	q->base = base;
	q->bits = HD_VIDEO_PXLFMT_BITS(o->buf_info.fmt);
	q->is_signed = HD_VIDEO_PXLFMT_SIGN(o->buf_info.fmt);
	q->estride = o->ofs[AI_OFS_L] ? o->ofs[AI_OFS_L] : (size_t)q->bits / 8;
	q->cstride = o->ofs[AI_OFS_C] ? o->ofs[AI_OFS_C] : (size_t)len * q->estride;
	union { int16_t s16[2]; uint16_t u16[2]; int8_t s8[2]; uint8_t u8[2]; } raw;
	int r0 = 0, r1 = q->bits == 16 ? 1000 : 100;
	if (q->bits == 16) { if (q->is_signed) { raw.s16[0] = r0; raw.s16[1] = r1; } else { raw.u16[0] = r0; raw.u16[1] = r1; } }
	else { if (q->is_signed) { raw.s8[0] = r0; raw.s8[1] = r1; } else { raw.u8[0] = r0; raw.u8[1] = r1; } }
	float f[2];
	vendor_ai_cpu_util_fixed2float(&raw, o->buf_info.fmt, f, o->quant.scale_ratio, 2, o->quant.zero_point);
	q->a = (f[1] - f[0]) / (r1 - r0);
	q->b = f[0];
}

static inline int q_raw(const QT *q, int c, int i)
{
	const unsigned char *p = q->base + c * q->cstride + (size_t)i * q->estride;
	if (q->bits == 16) return q->is_signed ? *(const int16_t *)p : *(const uint16_t *)p;
	return q->is_signed ? *(const int8_t *)p : *(const uint8_t *)p;
}

/* ------------------------------------------------------------------ API */
int nn_init(void)
{
	pthread_mutex_lock(&g_init_mx);
	int rc = 0;
	if (!g_init) {
		HD_RESULT r;
		if ((r = vendor_npu_mem_init()) != HD_OK) { fprintf(stderr, "[nvtnpu] mem_init fail %d\n", r); rc = -1; }
		else {
			VENDOR_NPU_DEV_CFG dev_cfg = {0};
			if ((r = vendor_npu_dev_init(&dev_cfg)) != HD_OK) { fprintf(stderr, "[nvtnpu] dev_init fail %d\n", r); rc = -1; }
			else g_init = 1;
		}
	}
	pthread_mutex_unlock(&g_init_mx);
	return rc;
}

void nn_close(void *h);

void *nn_open(const char *path)
{
	if (nn_init()) return NULL;
	NN *nn = calloc(1, sizeof(NN));
	pthread_mutex_init(&nn->mx, NULL);
	nn->oi_cls = nn->oi_box = -1;
	FILE *fm = fopen(path, "rb");
	if (!fm) { perror(path); free(nn); return NULL; }
	fseek(fm, 0, SEEK_END); size_t msz = ALIGN_CEIL_4(ftell(fm)); fseek(fm, 0, SEEK_SET);
	if (mem_alloc(&nn->model, "model", msz)) { fclose(fm); free(nn); return NULL; }
	size_t got = fread(nn->model.va, 1, msz, fm);
	fclose(fm);
	if (!got) { fprintf(stderr, "[nvtnpu] read %s failed\n", path); nn_close(nn); return NULL; }
	vendor_npu_mem_cache_sync(nn->model.va, nn->model.size, VENDOR_NPU_MEM_DMA_BIDIRECTIONAL);

	HD_RESULT r;
	VENDOR_NPU_MODEL_INFO mi = {0};
	mi.model_buf.pa = nn->model.pa; mi.model_buf.va = (uintptr_t)nn->model.va; mi.model_buf.size = nn->model.size;
	if ((r = vendor_npu_dev_get(VENDOR_NPU_CFG_MODEL_INFO, &mi)) != HD_OK) {
		fprintf(stderr, "[nvtnpu] model_info fail %d\n", r); nn_close(nn); return NULL;
	}
	if (mem_alloc(&nn->ronly, "ronly", mi.proc_mem.buf[NPU_PROC_BUF_RONLYBUF].size) ||
	    mem_alloc(&nn->work, "work", mi.proc_mem.buf[NPU_PROC_BUF_WORKBUF].size)) { nn_close(nn); return NULL; }
	VENDOR_NPU_PROC_CFG pc = {0};
	pc.model_buf = mi.model_buf;
	pc.proc_mem.buf[NPU_PROC_BUF_RONLYBUF].pa = nn->ronly.pa; pc.proc_mem.buf[NPU_PROC_BUF_RONLYBUF].va = (uintptr_t)nn->ronly.va;
	pc.proc_mem.buf[NPU_PROC_BUF_RONLYBUF].size = nn->ronly.size;
	pc.proc_mem.buf[NPU_PROC_BUF_WORKBUF].pa = nn->work.pa; pc.proc_mem.buf[NPU_PROC_BUF_WORKBUF].va = (uintptr_t)nn->work.va;
	pc.proc_mem.buf[NPU_PROC_BUF_WORKBUF].size = nn->work.size;
	pc.plugin[NPU_PLUGIN_CPU] = vendor_ai_cpu1_get_engine();
	if ((r = vendor_npu_net_open(&nn->pid, &pc, &nn->ni)) != HD_OK) {
		fprintf(stderr, "[nvtnpu] net_open fail %d\n", r); nn_close(nn); return NULL;
	}
	nn->opened = 1;
	if ((r = vendor_npu_net_start(nn->pid)) != HD_OK) { fprintf(stderr, "[nvtnpu] net_start fail %d\n", r); }
	if (nn->ni.in_buf_cnt != 1 || nn->ni.out_buf_cnt < 1 || nn->ni.out_buf_cnt > MAX_OUT) {
		fprintf(stderr, "[nvtnpu] need 1 input and 1..%d outputs (has %u / %u)\n", MAX_OUT, nn->ni.in_buf_cnt, nn->ni.out_buf_cnt);
		nn_close(nn); return NULL;
	}
	vendor_npu_net_get(nn->pid, nn->ni.in_path_list[0], &nn->ib);
	nn->W = nn->ib.buf_info.dim[AI_DIM_W]; nn->H = nn->ib.buf_info.dim[AI_DIM_H];
	nn->yuv = nn->ib.buf_info.fmt == HD_VIDEO_PXLFMT_YUV420;
	nn->C = nn->ib.buf_info.dim[AI_DIM_C];
	if (nn->yuv) nn->in_size = (size_t)nn->W * nn->H * 3 / 2;
	else {
		int bits = HD_VIDEO_PXLFMT_BITS(nn->ib.buf_info.fmt);
		int bpp = bits >= 8 * nn->C ? bits / 8 : (bits >= 16 ? bits / 8 : 1);   /* bytes per pixel and channel */
		if (bits == 24 || bits == 32) bpp = 1;                                  /* packed / planar RGB888 */
		nn->in_size = nn->ib.size ? nn->ib.size : (size_t)nn->W * nn->H * nn->C * bpp;
	}
	fprintf(stderr, "[nvtnpu] %s input ofs(L,C)=%llu,%llu size field=%llu\n", path,
	        (unsigned long long)nn->ib.ofs[AI_OFS_L], (unsigned long long)nn->ib.ofs[AI_OFS_C],
	        (unsigned long long)nn->ib.size);
	if (mem_alloc(&nn->in, "input", nn->in_size)) { nn_close(nn); return NULL; }
	nn->nout = nn->ni.out_buf_cnt;
	for (int i = 0; i < nn->nout; i++) {
		vendor_npu_net_get(nn->pid, nn->ni.out_path_list[i], &nn->ob[i]);
		char nm[16]; snprintf(nm, sizeof nm, "out%d", i);
		if (mem_alloc(&nn->out[i], nm, nn->ob[i].size)) { nn_close(nn); return NULL; }
		q_init(&nn->q[i], &nn->ob[i], nn->out[i].va);
		UINT32 *d = nn->ob[i].buf_info.dim;
		fprintf(stderr, "[nvtnpu] %s out%d dim(W,H,C,N)=%u,%u,%u,%u fmt=0x%08x\n", path, i, d[0], d[1], d[2], d[3],
		        nn->ob[i].buf_info.fmt);
	}
	fprintf(stderr, "[nvtnpu] %s input %dx%d c=%u fmt=0x%08x size=%zu (tool %s)\n", path, nn->W, nn->H,
	        nn->ib.buf_info.dim[AI_DIM_C], nn->ib.buf_info.fmt, nn->in_size, mi.tool_version);
	return nn;
}

void nn_close(void *h)
{
	NN *nn = h;
	if (!nn) return;
	if (nn->opened) { vendor_npu_net_stop(nn->pid); vendor_npu_net_close(nn->pid); }
	for (int i = 0; i < MAX_OUT; i++) mem_free(&nn->out[i]);
	mem_free(&nn->in); mem_free(&nn->work); mem_free(&nn->ronly); mem_free(&nn->model);
	free(nn->ax); free(nn->ay); free(nn->as);
	free(nn);
}

int nn_input_w(void *h) { return ((NN *)h)->W; }
int nn_input_h(void *h) { return ((NN *)h)->H; }
long nn_input_size(void *h) { return (long)((NN *)h)->in_size; }
int nn_input_yuv(void *h) { return ((NN *)h)->yuv; }
int nn_num_outputs(void *h) { return ((NN *)h)->nout; }
/* output i: channels and elements per channel */
int nn_output_c(void *h, int i) { return ((NN *)h)->ob[i].buf_info.dim[AI_DIM_C]; }
long nn_output_len(void *h, int i)
{
	UINT32 *d = ((NN *)h)->ob[i].buf_info.dim;
	return (long)d[AI_DIM_W] * d[AI_DIM_H];
}

static int run_locked(NN *nn, const void *input)
{
	memcpy(nn->in.va, input, nn->in_size);
	vendor_npu_mem_cache_sync(nn->in.va, nn->in_size, VENDOR_NPU_MEM_DMA_TO_DEVICE);
	VENDOR_NPU_BUF in = nn->ib;
	in.sign = MAKEFOURCC('A', 'B', 'U', 'F');
	in.pa = nn->in.pa; in.va = (uintptr_t)nn->in.va; in.size = nn->in_size;
	if (nn->yuv) {
		in.buf_info.dim[AI_DIM_W] = nn->W; in.buf_info.dim[AI_DIM_H] = nn->H; in.buf_info.dim[AI_DIM_C] = 2;
		in.ofs[AI_OFS_L] = nn->W;
		in.buf_info.fmt = HD_VIDEO_PXLFMT_YUV420;
	} else {
		/* planar RGB: one W x H plane per channel */
		if (!in.ofs[AI_OFS_L]) in.ofs[AI_OFS_L] = nn->W;
		if (!in.ofs[AI_OFS_C]) in.ofs[AI_OFS_C] = (UINT64)nn->W * nn->H;
	}
	HD_RESULT r;
	if ((r = vendor_npu_net_set(nn->pid, nn->ni.in_path_list[0], &in)) != HD_OK) {
		fprintf(stderr, "[nvtnpu] set input fail %d\n", r); return -1;
	}
	for (int i = 0; i < nn->nout; i++) {
		VENDOR_NPU_BUF o = nn->ob[i];
		o.pa = nn->out[i].pa; o.va = (uintptr_t)nn->out[i].va; o.size = nn->out[i].size;
		vendor_npu_net_set(nn->pid, nn->ni.out_path_list[i], &o);
	}
	UINT32 pri = VENDOR_AI_JOB_PRI(0), mask = VENDOR_AI_CORE_MASK_DEFAULT;
	vendor_npu_net_set(nn->pid, VENDOR_NPU_NET_PARAM_JOB_PRI, &pri);
	vendor_npu_net_set(nn->pid, VENDOR_NPU_NET_PARAM_CORE_MASK, &mask);
	if ((r = vendor_npu_net_proc(nn->pid)) != HD_OK) { fprintf(stderr, "[nvtnpu] proc fail %d\n", r); return -1; }
	for (int i = 0; i < nn->nout; i++)
		vendor_npu_mem_cache_sync(nn->out[i].va, nn->out[i].size, VENDOR_NPU_MEM_DMA_FROM_DEVICE);
	return 0;
}

static void out_float_locked(NN *nn, int i, float *dst)
{
	int ch = nn_output_c(nn, i);
	long len = nn_output_len(nn, i);
	const QT *q = &nn->q[i];
	for (int c = 0; c < ch; c++)
		for (long k = 0; k < len; k++) dst[c * len + k] = q->a * q_raw(q, c, (int)k) + q->b;
}

/* run on `input` (nn_input_size bytes) and copy every output, dequantised, into outs[i]
 * (nn_output_c * nn_output_len floats each, channel-major). outs may be NULL for a dry run. */
int nn_run(void *h, const void *input, float **outs)
{
	NN *nn = h;
	pthread_mutex_lock(&nn->mx);
	int rc = run_locked(nn, input);
	if (!rc && outs)
		for (int i = 0; i < nn->nout; i++) if (outs[i]) out_float_locked(nn, i, outs[i]);
	pthread_mutex_unlock(&nn->mx);
	return rc;
}

/* ------------------------------------------------------------------ YOLO26 */
static int setup_yolo(NN *nn, int ltrb)
{
	if (nn->oi_cls >= 0) return 0;
	if (nn->nout != 2) { fprintf(stderr, "[nvtnpu] yolo26 model must have 2 outputs\n"); return -1; }
	for (int i = 0; i < 2; i++) {
		int ch = nn_output_c(nn, i), len = (int)nn_output_len(nn, i);
		if (ch == 4) { nn->oi_box = i; nn->n = len; } else { nn->oi_cls = i; nn->nc = ch; }
	}
	if (nn->oi_cls < 0 || nn->oi_box < 0) { fprintf(stderr, "[nvtnpu] cannot identify class / box outputs\n"); return -1; }
	if (ltrb) {
		static const int strides[3] = {8, 16, 32};
		int n = nn->n, k = 0;
		nn->ax = malloc(sizeof(float) * n); nn->ay = malloc(sizeof(float) * n); nn->as = malloc(sizeof(float) * n);
		for (int s = 0; s < 3; s++) {
			int gw = nn->W / strides[s], gh = nn->H / strides[s];
			for (int y = 0; y < gh; y++)
				for (int x = 0; x < gw; x++) {
					if (k >= n) goto bad;
					nn->ax[k] = x + 0.5f; nn->ay[k] = y + 0.5f; nn->as[k] = strides[s]; k++;
				}
		}
		if (k != n) goto bad;
	}
	fprintf(stderr, "[nvtnpu] yolo26: %d classes, %d anchors, box=%s\n", nn->nc, nn->n, ltrb ? "ltrb" : "decoded");
	return 0;
bad:
	fprintf(stderr, "[nvtnpu] ltrb anchors for %dx%d do not match %d outputs\n", nn->W, nn->H, nn->n);
	nn->oi_cls = -1;
	return -1;
}

static int cmp_conf(const void *a, const void *b)
{
	float d = ((const DET *)b)->conf - ((const DET *)a)->conf;
	return (d > 0) - (d < 0);
}

/* NV12 frame of the model's input size -> up to max rows of (x1, y1, x2, y2, conf, cls) in model pixels.
 * only_cls < 0: all classes. contain > 0: also drop a box with more than that fraction inside a kept box.
 * Returns the number of detections, or -1 on error. */
int nn_yolo26(void *h, const void *nv12, float conf, float iou, float contain, int only_cls, int ltrb,
              float *out, int max)
{
	NN *nn = h;
	pthread_mutex_lock(&nn->mx);
	int no = -1;
	if (setup_yolo(nn, ltrb) || run_locked(nn, nv12)) goto done;
	const QT *qc = &nn->q[nn->oi_cls], *qb = &nn->q[nn->oi_box];
	const int n = nn->n, W = nn->W, H = nn->H;
	const float lt = logf(conf / (1.f - conf));
	const int rt = (int)floorf((lt - qc->b) / qc->a);
	const int c0 = only_cls >= 0 ? only_cls : 0, c1 = only_cls >= 0 ? only_cls + 1 : nn->nc;
	int nk = 0;
	for (int i = 0; i < n; i++) {
		int best = -1, br = rt;
		for (int c = c0; c < c1; c++) {
			int v = q_raw(qc, c, i);
			if (v > br) { br = v; best = c; }
		}
		if (best < 0 || nk >= MAX_CAND) continue;
		float v0 = qb->a * q_raw(qb, 0, i) + qb->b, v1 = qb->a * q_raw(qb, 1, i) + qb->b;
		float v2 = qb->a * q_raw(qb, 2, i) + qb->b, v3 = qb->a * q_raw(qb, 3, i) + qb->b;
		float x1, y1, x2, y2;
		if (ltrb) {
			float s = nn->as[i];
			x1 = (nn->ax[i] - v0) * s; y1 = (nn->ay[i] - v1) * s; x2 = (nn->ax[i] + v2) * s; y2 = (nn->ay[i] + v3) * s;
		} else {
			x1 = v0 - v2 / 2; y1 = v1 - v3 / 2; x2 = v0 + v2 / 2; y2 = v1 + v3 / 2;
		}
		DET *d = &nn->cand[nk++];
		d->x1 = fmaxf(0, x1); d->y1 = fmaxf(0, y1); d->x2 = fminf(W - 1, x2); d->y2 = fminf(H - 1, y2);
		d->conf = 1.f / (1.f + expf(-(qc->a * br + qc->b)));
		d->cls = best;
	}
	qsort(nn->cand, nk, sizeof(DET), cmp_conf);
	no = 0;
	for (int i = 0; i < nk && no < max; i++) {
		const DET *c = &nn->cand[i];
		int keep = 1;
		for (int j = 0; j < no && keep; j++) {
			const float *k = out + 6 * j;
			if ((int)k[5] != c->cls) continue;
			float ix = fminf(k[2], c->x2) - fmaxf(k[0], c->x1), iy = fminf(k[3], c->y2) - fmaxf(k[1], c->y1);
			if (ix <= 0 || iy <= 0) continue;
			float in = ix * iy, aa = (k[2] - k[0]) * (k[3] - k[1]), ab = (c->x2 - c->x1) * (c->y2 - c->y1);
			if (in / (aa + ab - in) > iou) keep = 0;
			else if (contain > 0 && in / fminf(aa, ab) > contain) keep = 0;
		}
		if (!keep) continue;
		float *o = out + 6 * no++;
		o[0] = c->x1; o[1] = c->y1; o[2] = c->x2; o[3] = c->y2; o[4] = c->conf; o[5] = (float)c->cls;
	}
done:
	pthread_mutex_unlock(&nn->mx);
	return no;
}
