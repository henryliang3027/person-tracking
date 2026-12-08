/*
 * yolo26_npu — run an Ultralytics YOLO26 model (converted by Novaic compiler.V30)
 * directly on the NT98800 NPU at any input size, with our own post-processing.
 *
 * Model must be cut to two outputs (see cut_yolo26_nvt.py):
 *   class logits  [1, NC, N]   (before Sigmoid)
 *   decoded boxes [1, 4,  N]   (cx, cy, w, h in model-input pixels)
 * and compiled with YUV420 (NV12) input of the model size.
 *
 * Data flow:  NV12 frames (model W x H) on stdin
 *             -> NPU -> sigmoid / conf filter / NMS / optional smoothing
 *             -> detections as text on stderr (or --log file)
 *             -> optionally (--draw) the same NV12 frame with boxes on stdout,
 *                letter-boxed into --out-w x --out-h (e.g. 1920x1080 for HDMI)
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <signal.h>
#include <unistd.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include "hdal.h"
#include "vendor_npu.h"
#include "vendor_npu_mem.h"

/* from vendor_ai_cpu/vendor_ai_cpu.h (that header drags in many internal headers) */
extern void *vendor_ai_cpu1_get_engine(void);
extern HD_RESULT vendor_ai_cpu_util_fixed2float(VOID *in_data, HD_VIDEO_PXLFMT in_fmt, FLOAT *out_data,
                                                FLOAT out_scale_ratio, INT32 data_size, INT32 zero_point);

#define MAX_DET   512
#define MAX_TRK   256
#define MAX_CLS   1024

typedef struct { unsigned long pa; void *va; size_t size; } MEM;
typedef struct { float x1, y1, x2, y2, conf; int cls; } DET;
typedef struct { DET d; int id, age, miss; } TRK;

static volatile int g_stop = 0;
static volatile int g_sig = 0;
static void on_sig(int s) { g_sig = s; g_stop = 1; }

static char g_labels[MAX_CLS][48];
static int  g_nlabels = 0;

/* ------------------------------------------------------------------ options */
static struct {
	const char *model, *labels, *log;
	float conf, iou;
	int draw, out_w, out_h, smooth, hold, quiet, max_frames, only_cls, thick;
	int dump_first;           /* (unused, kept for option compatibility) */
	int check;                /* compare fast raw post-process against float reference on first frame */
	int ltrb;                 /* box output is raw l,t,r,b grid distances (decode on CPU) */
	float contain;            /* extra NMS: drop a box whose area lies > contain inside a kept box (0 = off) */
} opt = { .conf = 0.5f, .iou = 0.45f, .smooth = 1, .hold = 2, .max_frames = -1, .only_cls = -1, .thick = 3 };

static void usage(const char *p)
{
	fprintf(stderr,
	"usage: %s -m model.bin -l labels.txt [options] < nv12_frames\n"
	"  -c CONF     confidence threshold (default 0.5)\n"
	"  -i IOU      NMS IoU threshold (default 0.45)\n"
	"  -k CLS      only keep this class id (e.g. 0 = person)\n"
	"  --draw WxH  write annotated NV12 frames (WxH, letter-boxed) to stdout\n"
	"  --thick N   box line thickness (default 3)\n"
	"  --no-smooth disable box smoothing / short-gap hold\n"
	"  --hold N    keep a lost box for N frames (default 2)\n"
	"  --log FILE  write detections to FILE instead of stderr\n"
	"  -q          no per-frame detection lines (stats only)\n"
	"  -n N        stop after N frames\n"
	"  --check     on the first frame, compare the fast post-process with the float reference\n"
	"  --ltrb      model box output is raw l,t,r,b grid distances (cut with --box ltrb); decode on CPU\n"
	"  --contain F also suppress a box if more than F of it lies inside a higher-scored box (e.g. 0.7)\n", p);
	exit(1);
}

static void parse_args(int argc, char **argv)
{
	for (int i = 1; i < argc; i++) {
		const char *a = argv[i];
#define NEXT() (i + 1 < argc ? argv[++i] : (usage(argv[0]), ""))
		if (!strcmp(a, "-m")) opt.model = NEXT();
		else if (!strcmp(a, "-l")) opt.labels = NEXT();
		else if (!strcmp(a, "-c")) opt.conf = atof(NEXT());
		else if (!strcmp(a, "-i")) opt.iou = atof(NEXT());
		else if (!strcmp(a, "-k")) opt.only_cls = atoi(NEXT());
		else if (!strcmp(a, "-n")) opt.max_frames = atoi(NEXT());
		else if (!strcmp(a, "-q")) opt.quiet = 1;
		else if (!strcmp(a, "--log")) opt.log = NEXT();
		else if (!strcmp(a, "--thick")) opt.thick = atoi(NEXT());
		else if (!strcmp(a, "--hold")) opt.hold = atoi(NEXT());
		else if (!strcmp(a, "--no-smooth")) opt.smooth = 0;
		else if (!strcmp(a, "--dump")) opt.dump_first = 1;
		else if (!strcmp(a, "--check")) opt.check = 1;
		else if (!strcmp(a, "--ltrb")) opt.ltrb = 1;
		else if (!strcmp(a, "--contain")) opt.contain = atof(NEXT());
		else if (!strcmp(a, "--draw")) {
			opt.draw = 1;
			if (sscanf(NEXT(), "%dx%d", &opt.out_w, &opt.out_h) != 2) usage(argv[0]);
		} else usage(argv[0]);
	}
	if (!opt.model || !opt.labels) usage(argv[0]);
}

/* ------------------------------------------------------------------ helpers */
static double now_ms(void)
{
	struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int mem_alloc(MEM *m, const char *name, size_t size)
{
	char nm[24]; snprintf(nm, sizeof nm, "%s", name);
	if (vendor_npu_mem_alloc_pa(nm, &m->pa, &m->va, size) != HD_OK) {
		fprintf(stderr, "alloc %s (%zu) failed\n", name, size);
		return -1;
	}
	m->size = size;
	return 0;
}
static void mem_free(MEM *m) { if (m->va) vendor_npu_mem_free_pa(m->pa, m->va); m->va = NULL; }

static size_t read_full(int fd, void *buf, size_t n)
{
	size_t got = 0;
	while (got < n) {
		ssize_t r = read(fd, (char *)buf + got, n - got);
		if (r < 0 && (errno == EINTR || errno == EAGAIN)) {
			if (errno == EAGAIN) { struct pollfd p = { fd, POLLIN, 0 }; poll(&p, 1, 1000); }
			if (g_stop) break;
			continue;
		}
		if (r <= 0) {
			if (r < 0) fprintf(stderr, "[yolo26_npu] read frame failed: %s\n", strerror(errno));
			else if (got) fprintf(stderr, "[yolo26_npu] input ended mid-frame (%zu/%zu bytes)\n", got, n);
			break;
		}
		got += r;
	}
	return got;
}
static int write_full(int fd, const void *buf, size_t n)
{
	size_t put = 0;
	while (put < n) {
		ssize_t r = write(fd, (const char *)buf + put, n - put);
		if (r < 0 && (errno == EINTR || errno == EAGAIN)) {
			if (errno == EAGAIN) { struct pollfd p = { fd, POLLOUT, 0 }; poll(&p, 1, 1000); }
			if (g_stop) return -1;
			continue;
		}
		if (r <= 0) { fprintf(stderr, "[yolo26_npu] write frame failed: %s\n", strerror(errno)); return -1; }
		put += r;
	}
	return 0;
}

static void load_labels(const char *path)
{
	FILE *f = fopen(path, "r");
	if (!f) { fprintf(stderr, "cannot open labels %s\n", path); exit(1); }
	while (g_nlabels < MAX_CLS && fgets(g_labels[g_nlabels], sizeof g_labels[0], f)) {
		char *s = g_labels[g_nlabels];
		s[strcspn(s, "\r\n")] = 0;
		g_nlabels++;
	}
	fclose(f);
}

/* ------------------------------------------------------------------ post-process */
static float iou(const DET *a, const DET *b)
{
	float ix = fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1);
	float iy = fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1);
	if (ix <= 0 || iy <= 0) return 0;
	float in = ix * iy;
	float ua = (a->x2 - a->x1) * (a->y2 - a->y1) + (b->x2 - b->x1) * (b->y2 - b->y1) - in;
	return ua > 0 ? in / ua : 0;
}
static int cmp_conf(const void *a, const void *b)
{
	float d = ((const DET *)b)->conf - ((const DET *)a)->conf;
	return (d > 0) - (d < 0);
}

/* ---- box decoding --------------------------------------------------------------------------
 * decoded model (default): box = cx, cy, w, h in model-input pixels
 * --ltrb model           : box = l, t, r, b in grid units; anchors (gx+0.5, gy+0.5) for strides 8/16/32 */
static float *g_ax, *g_ay, *g_as;   /* anchor x, y (grid units) and stride per anchor */

static int build_anchors(int W, int H, int n)
{
	static const int strides[3] = {8, 16, 32};
	g_ax = malloc(sizeof(float) * n); g_ay = malloc(sizeof(float) * n); g_as = malloc(sizeof(float) * n);
	int k = 0;
	for (int s = 0; s < 3; s++) {
		int gw = W / strides[s], gh = H / strides[s];
		for (int y = 0; y < gh; y++)
			for (int x = 0; x < gw; x++) {
				if (k >= n) return -1;
				g_ax[k] = x + 0.5f; g_ay[k] = y + 0.5f; g_as[k] = strides[s]; k++;
			}
	}
	return k == n ? 0 : -1;
}

static inline void decode_box(DET *d, int i, float v0, float v1, float v2, float v3, int img_w, int img_h)
{
	float x1, y1, x2, y2;
	if (opt.ltrb) {
		float s = g_as[i];
		x1 = (g_ax[i] - v0) * s; y1 = (g_ay[i] - v1) * s;
		x2 = (g_ax[i] + v2) * s; y2 = (g_ay[i] + v3) * s;
	} else {
		x1 = v0 - v2 / 2; y1 = v1 - v3 / 2; x2 = v0 + v2 / 2; y2 = v1 + v3 / 2;
	}
	d->x1 = fmaxf(0, x1); d->y1 = fmaxf(0, y1);
	d->x2 = fminf(img_w - 1, x2); d->y2 = fminf(img_h - 1, y2);
}

/* NMS: suppress a lower-scored box of the same class if IoU > --iou, or (when --contain > 0)
 * if more than that fraction of the smaller box lies inside the kept box */
static int nms_keep(const DET *kept, const DET *c)
{
	if (kept->cls != c->cls) return 1;
	float ix = fminf(kept->x2, c->x2) - fmaxf(kept->x1, c->x1);
	float iy = fminf(kept->y2, c->y2) - fmaxf(kept->y1, c->y1);
	if (ix <= 0 || iy <= 0) return 1;
	float in = ix * iy;
	float aa = (kept->x2 - kept->x1) * (kept->y2 - kept->y1), ab = (c->x2 - c->x1) * (c->y2 - c->y1);
	if (in / (aa + ab - in) > opt.iou) return 0;
	if (opt.contain > 0 && in / fminf(aa, ab) > opt.contain) return 0;
	return 1;
}

/* cls: [nc][n] logits, box: [4][n] -> dets (after NMS) */
static int postprocess(const float *cls, const float *box, int nc, int n, int img_w, int img_h, DET *out)
{
	static DET cand[8192];
	int nk = 0;
	const float lt = logf(opt.conf / (1.f - opt.conf));    /* threshold in logit domain */
	for (int i = 0; i < n; i++) {
		int best = -1; float bl = lt;
		if (opt.only_cls >= 0) {
			float v = cls[opt.only_cls * n + i];
			if (v > bl) { bl = v; best = opt.only_cls; }
		} else {
			for (int c = 0; c < nc; c++) {
				float v = cls[c * n + i];
				if (v > bl) { bl = v; best = c; }
			}
		}
		if (best < 0 || nk >= (int)(sizeof cand / sizeof cand[0])) continue;
		DET *d = &cand[nk++];
		decode_box(d, i, box[i], box[n + i], box[2 * n + i], box[3 * n + i], img_w, img_h);
		d->conf = 1.f / (1.f + expf(-bl));
		d->cls = best;
	}
	qsort(cand, nk, sizeof(DET), cmp_conf);
	int no = 0;
	for (int i = 0; i < nk && no < MAX_DET; i++) {
		int keep = 1;
		for (int j = 0; j < no && keep; j++) keep = nms_keep(&out[j], &cand[i]);
		if (keep) out[no++] = cand[i];
	}
	return no;
}

/* ---- fast path: work on the raw fixed-point outputs ------------------------------------------
 * Dequantisation is linear (f = a * raw + b), so the class argmax and the confidence threshold can be
 * evaluated on the raw integers; only anchors above the threshold are converted to float. */
typedef struct {
	const unsigned char *base;   /* va of channel 0 */
	size_t cstride, estride;     /* bytes between channels / between anchors */
	int bits, is_signed;
	float a, b;                  /* float = a * raw + b */
} QT;

static inline int q_raw(const QT *q, int c, int i)
{
	const unsigned char *p = q->base + c * q->cstride + (size_t)i * q->estride;
	if (q->bits == 16) return q->is_signed ? *(const int16_t *)p : *(const uint16_t *)p;
	return q->is_signed ? *(const int8_t *)p : *(const uint8_t *)p;
}

static void q_init(QT *q, const VENDOR_NPU_BUF *o)
{
	int len = o->buf_info.dim[AI_DIM_W] * o->buf_info.dim[AI_DIM_H];
	q->bits = HD_VIDEO_PXLFMT_BITS(o->buf_info.fmt);
	q->is_signed = HD_VIDEO_PXLFMT_SIGN(o->buf_info.fmt);
	q->estride = o->ofs[AI_OFS_L] ? o->ofs[AI_OFS_L] : (size_t)q->bits / 8;
	q->cstride = o->ofs[AI_OFS_C] ? o->ofs[AI_OFS_C] : (size_t)len * q->estride;
	/* fit a, b through the vendor conversion with two known raw values */
	union { int16_t s16[2]; uint16_t u16[2]; int8_t s8[2]; uint8_t u8[2]; } raw;
	int r0 = 0, r1 = q->bits == 16 ? 1000 : 100;
	if (q->bits == 16) { if (q->is_signed) { raw.s16[0] = r0; raw.s16[1] = r1; } else { raw.u16[0] = r0; raw.u16[1] = r1; } }
	else { if (q->is_signed) { raw.s8[0] = r0; raw.s8[1] = r1; } else { raw.u8[0] = r0; raw.u8[1] = r1; } }
	float f[2];
	vendor_ai_cpu_util_fixed2float(&raw, o->buf_info.fmt, f, o->quant.scale_ratio, 2, o->quant.zero_point);
	q->a = (f[1] - f[0]) / (r1 - r0);
	q->b = f[0];
}

static int postprocess_raw(const QT *qc, const QT *qb, int nc, int n, int img_w, int img_h, DET *out)
{
	static DET cand[8192];
	int nk = 0;
	const float lt = logf(opt.conf / (1.f - opt.conf));
	/* raw threshold (a > 0 for any sane quantisation) */
	const int rt = (int)floorf((lt - qc->b) / qc->a);
	const int c0 = opt.only_cls >= 0 ? opt.only_cls : 0, c1 = opt.only_cls >= 0 ? opt.only_cls + 1 : nc;
	for (int i = 0; i < n; i++) {
		int best = -1, br = rt;
		for (int c = c0; c < c1; c++) {
			int v = q_raw(qc, c, i);
			if (v > br) { br = v; best = c; }
		}
		if (best < 0 || nk >= (int)(sizeof cand / sizeof cand[0])) continue;
		DET *d = &cand[nk++];
		decode_box(d, i, qb->a * q_raw(qb, 0, i) + qb->b, qb->a * q_raw(qb, 1, i) + qb->b,
		           qb->a * q_raw(qb, 2, i) + qb->b, qb->a * q_raw(qb, 3, i) + qb->b, img_w, img_h);
		d->conf = 1.f / (1.f + expf(-(qc->a * br + qc->b)));
		d->cls = best;
	}
	qsort(cand, nk, sizeof(DET), cmp_conf);
	int no = 0;
	for (int i = 0; i < nk && no < MAX_DET; i++) {
		int keep = 1;
		for (int j = 0; j < no && keep; j++) keep = nms_keep(&out[j], &cand[i]);
		if (keep) out[no++] = cand[i];
	}
	return no;
}

/* simple IoU tracker: smooths box coordinates (EMA) and bridges short misses */
static TRK g_trk[MAX_TRK];
static int g_ntrk = 0, g_next_id = 1;

static int smooth(DET *d, int nd)
{
	int used[MAX_DET] = {0};
	const float a = 0.5f;          /* EMA weight of the new observation */
	for (int t = 0; t < g_ntrk; t++) {
		TRK *tr = &g_trk[t];
		int bj = -1; float bi = 0.3f;
		for (int j = 0; j < nd; j++) {
			if (used[j] || d[j].cls != tr->d.cls) continue;
			float v = iou(&tr->d, &d[j]);
			if (v > bi) { bi = v; bj = j; }
		}
		if (bj >= 0) {
			used[bj] = 1;
			tr->d.x1 = a * d[bj].x1 + (1 - a) * tr->d.x1;
			tr->d.y1 = a * d[bj].y1 + (1 - a) * tr->d.y1;
			tr->d.x2 = a * d[bj].x2 + (1 - a) * tr->d.x2;
			tr->d.y2 = a * d[bj].y2 + (1 - a) * tr->d.y2;
			tr->d.conf = d[bj].conf;
			tr->miss = 0; tr->age++;
		} else {
			tr->miss++;
		}
	}
	/* drop tracks missing too long */
	int k = 0;
	for (int t = 0; t < g_ntrk; t++) if (g_trk[t].miss <= opt.hold) g_trk[k++] = g_trk[t];
	g_ntrk = k;
	/* new tracks */
	for (int j = 0; j < nd && g_ntrk < MAX_TRK; j++)
		if (!used[j]) { g_trk[g_ntrk].d = d[j]; g_trk[g_ntrk].id = g_next_id++; g_trk[g_ntrk].age = 1; g_trk[g_ntrk].miss = 0; g_ntrk++; }
	/* output: all live tracks */
	int no = 0;
	for (int t = 0; t < g_ntrk && no < MAX_DET; t++) d[no++] = g_trk[t].d;
	return no;
}

/* ------------------------------------------------------------------ drawing on NV12 */
static const unsigned char FONT[][7] = {   /* 5x7, rows top->bottom, 5 LSBs */
	{0,0,0,0,0,0,0},                               /* ' ' */
	{0x0e,0x11,0x13,0x15,0x19,0x11,0x0e},{0x04,0x0c,0x04,0x04,0x04,0x04,0x0e},   /* 0 1 */
	{0x0e,0x11,0x01,0x02,0x04,0x08,0x1f},{0x1f,0x02,0x04,0x02,0x01,0x11,0x0e},   /* 2 3 */
	{0x02,0x06,0x0a,0x12,0x1f,0x02,0x02},{0x1f,0x10,0x1e,0x01,0x01,0x11,0x0e},   /* 4 5 */
	{0x06,0x08,0x10,0x1e,0x11,0x11,0x0e},{0x1f,0x01,0x02,0x04,0x08,0x08,0x08},   /* 6 7 */
	{0x0e,0x11,0x11,0x0e,0x11,0x11,0x0e},{0x0e,0x11,0x11,0x0f,0x01,0x02,0x0c},   /* 8 9 */
	{0,0,0,0,0,0x0c,0x0c},                          /* . */
	{0x00,0x00,0x0e,0x01,0x0f,0x11,0x0f},{0x10,0x10,0x16,0x19,0x11,0x11,0x1e},   /* a b */
	{0x00,0x00,0x0e,0x10,0x10,0x11,0x0e},{0x01,0x01,0x0d,0x13,0x11,0x11,0x0f},   /* c d */
	{0x00,0x00,0x0e,0x11,0x1f,0x10,0x0e},{0x06,0x09,0x08,0x1c,0x08,0x08,0x08},   /* e f */
	{0x00,0x0f,0x11,0x11,0x0f,0x01,0x0e},{0x10,0x10,0x16,0x19,0x11,0x11,0x11},   /* g h */
	{0x04,0x00,0x0c,0x04,0x04,0x04,0x0e},{0x02,0x00,0x06,0x02,0x02,0x12,0x0c},   /* i j */
	{0x10,0x10,0x12,0x14,0x18,0x14,0x12},{0x0c,0x04,0x04,0x04,0x04,0x04,0x0e},   /* k l */
	{0x00,0x00,0x1a,0x15,0x15,0x11,0x11},{0x00,0x00,0x16,0x19,0x11,0x11,0x11},   /* m n */
	{0x00,0x00,0x0e,0x11,0x11,0x11,0x0e},{0x00,0x00,0x1e,0x11,0x1e,0x10,0x10},   /* o p */
	{0x00,0x00,0x0d,0x13,0x0f,0x01,0x01},{0x00,0x00,0x16,0x19,0x10,0x10,0x10},   /* q r */
	{0x00,0x00,0x0e,0x10,0x0e,0x01,0x1e},{0x08,0x08,0x1c,0x08,0x08,0x09,0x06},   /* s t */
	{0x00,0x00,0x11,0x11,0x11,0x13,0x0d},{0x00,0x00,0x11,0x11,0x11,0x0a,0x04},   /* u v */
	{0x00,0x00,0x11,0x11,0x15,0x15,0x0a},{0x00,0x00,0x11,0x0a,0x04,0x0a,0x11},   /* w x */
	{0x00,0x00,0x11,0x11,0x0f,0x01,0x0e},{0x00,0x00,0x1f,0x02,0x04,0x08,0x1f},   /* y z */
};
static int glyph(char ch)
{
	if (ch >= '0' && ch <= '9') return 1 + ch - '0';
	if (ch == '.') return 11;
	if (ch >= 'a' && ch <= 'z') return 12 + ch - 'a';
	if (ch >= 'A' && ch <= 'Z') return 12 + ch - 'A';
	return 0;
}

typedef struct { unsigned char *y, *uv; int w, h, stride; } NV12;

static void fill(NV12 *f, int x1, int y1, int x2, int y2, int Y, int U, int V)
{
	if (x1 < 0) x1 = 0; if (y1 < 0) y1 = 0;
	if (x2 > f->w) x2 = f->w; if (y2 > f->h) y2 = f->h;
	for (int y = y1; y < y2; y++) memset(f->y + y * f->stride + x1, Y, x2 - x1 > 0 ? x2 - x1 : 0);
	for (int y = y1 / 2; y < (y2 + 1) / 2; y++)
		for (int x = x1 / 2; x < (x2 + 1) / 2; x++) {
			f->uv[y * f->stride + 2 * x] = U; f->uv[y * f->stride + 2 * x + 1] = V;
		}
}
static void rect(NV12 *f, int x1, int y1, int x2, int y2, int t, int Y, int U, int V)
{
	fill(f, x1, y1, x2, y1 + t, Y, U, V); fill(f, x1, y2 - t, x2, y2, Y, U, V);
	fill(f, x1, y1, x1 + t, y2, Y, U, V); fill(f, x2 - t, y1, x2, y2, Y, U, V);
}
static void text(NV12 *f, int x, int y, const char *s, int scale)
{
	for (; *s; s++, x += 6 * scale) {
		const unsigned char *g = FONT[glyph(*s)];
		for (int r = 0; r < 7; r++)
			for (int c = 0; c < 5; c++)
				if (g[r] & (0x10 >> c)) {
					int px = x + c * scale, py = y + r * scale;
					if (px >= 0 && py >= 0 && px + scale <= f->w && py + scale <= f->h)
						for (int dy = 0; dy < scale; dy++) memset(f->y + (py + dy) * f->stride + px, 235, scale);
				}
	}
}
static void color_of(int cls, int *Y, int *U, int *V)
{
	static const int pal[6][3] = {{145, 54, 34}, {82, 90, 240}, {41, 240, 110}, {210, 16, 146}, {170, 166, 16}, {107, 202, 222}};
	const int *p = pal[cls % 6]; *Y = p[0]; *U = p[1]; *V = p[2];
}

/* ------------------------------------------------------------------ pipeline */
/* 3-stage pipeline over NSLOT buffers:  reader thread (FREE -> FILLED)  ->  main/NPU (FILLED -> READY)
 * ->  post thread (READY -> FREE).  Reading the next frame, NPU inference and post/draw all overlap. */
#define NSLOT 3
enum { SLOT_FREE = 0, SLOT_FILLED = 1, SLOT_READY = 2 };
typedef struct { MEM in, out[2]; long frame; int state; } SLOT;
static SLOT g_slot[NSLOT];
static pthread_mutex_t g_mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
static volatile int g_reader_eof = 0;
static size_t g_frame_sz;
static double g_t_read = 0;

static void *reader_thread(void *arg)
{
	(void)arg;
	for (long k = 0; opt.max_frames < 0 || k < opt.max_frames; k++) {
		SLOT *sl = &g_slot[k % NSLOT];
		pthread_mutex_lock(&g_mx);
		while (sl->state != SLOT_FREE && !g_stop) pthread_cond_wait(&g_cv, &g_mx);
		pthread_mutex_unlock(&g_mx);
		if (g_stop) break;
		double t0 = now_ms();
		size_t got = read_full(0, sl->in.va, g_frame_sz);
		if (got != g_frame_sz) { fprintf(stderr, "[yolo26_npu] input EOF after %ld frames (got %zu)\n", k, got); break; }
		vendor_npu_mem_cache_sync(sl->in.va, g_frame_sz, VENDOR_NPU_MEM_DMA_TO_DEVICE);
		g_t_read += now_ms() - t0;
		pthread_mutex_lock(&g_mx);
		sl->frame = k; sl->state = SLOT_FILLED;
		pthread_cond_broadcast(&g_cv);
		pthread_mutex_unlock(&g_mx);
	}
	pthread_mutex_lock(&g_mx);
	g_reader_eof = 1;
	pthread_cond_broadcast(&g_cv);
	pthread_mutex_unlock(&g_mx);
	return NULL;
}

typedef struct {
	int W, H, nc, n, oi_cls, oi_box;
	VENDOR_NPU_BUF ob[2];
	FILE *flog;
	int frame_fd;
	unsigned char *canvas; NV12 cv; int ox, oy;
	volatile int input_done, post_failed;
	/* stats */
	double t_start, t_post, t_draw, npu_ms, t_last;
	long frames, ndet_sum;
} CTX;

static void check_against_float(CTX *c, SLOT *sl, const QT *qc, const QT *qb)
{
	/* reference: full vendor dequantisation + float post-process */
	float *fcls = malloc(sizeof(float) * c->nc * c->n), *fbox = malloc(sizeof(float) * 4 * c->n);
	for (int i = 0; i < 2; i++) {
		const QT *q = (i == c->oi_cls) ? qc : qb;
		int ch = (i == c->oi_cls) ? c->nc : 4;
		float *dst = (i == c->oi_cls) ? fcls : fbox;
		for (int k = 0; k < ch; k++)
			vendor_ai_cpu_util_fixed2float((void *)(q->base + k * q->cstride), c->ob[i].buf_info.fmt, dst + (size_t)k * c->n,
			                               c->ob[i].quant.scale_ratio, c->n, c->ob[i].quant.zero_point);
	}
	float maxerr = 0;
	for (int i = 0; i < c->n; i += 97) {
		float e = fabsf(qc->a * q_raw(qc, 0, i) + qc->b - fcls[i]);
		if (e > maxerr) maxerr = e;
	}
	DET a[MAX_DET], b[MAX_DET];
	int na = postprocess(fcls, fbox, c->nc, c->n, c->W, c->H, a);
	int nb = postprocess_raw(qc, qb, c->nc, c->n, c->W, c->H, b);
	fprintf(stderr, "[yolo26_npu] check: linear dequant max err %.5f; float path %d dets, fast path %d dets\n", maxerr, na, nb);
	for (int j = 0; j < na && j < nb && j < 5; j++)
		fprintf(stderr, "    float %.3f %.1f %.1f %.1f %.1f  | fast %.3f %.1f %.1f %.1f %.1f\n",
		        a[j].conf, a[j].x1, a[j].y1, a[j].x2, a[j].y2, b[j].conf, b[j].x1, b[j].y1, b[j].x2, b[j].y2);
	free(fcls); free(fbox);
	(void)sl;
}

static void *post_thread(void *arg)
{
	CTX *c = arg;
	DET dets[MAX_DET];
	long want = 0;
	c->t_last = now_ms();
	for (;;) {
		SLOT *sl = &g_slot[want % NSLOT];
		pthread_mutex_lock(&g_mx);
		while (sl->state != SLOT_READY && !c->input_done && !g_stop) pthread_cond_wait(&g_cv, &g_mx);
		int ready = sl->state == SLOT_READY;
		pthread_mutex_unlock(&g_mx);
		if (!ready) break;

		double t1 = now_ms();
		QT qc, qb;
		VENDOR_NPU_BUF oc = c->ob[c->oi_cls], obx = c->ob[c->oi_box];
		q_init(&qc, &oc); qc.base = sl->out[c->oi_cls].va;
		q_init(&qb, &obx); qb.base = sl->out[c->oi_box].va;
		if (opt.check && want == 0) check_against_float(c, sl, &qc, &qb);
		int nd = postprocess_raw(&qc, &qb, c->nc, c->n, c->W, c->H, dets);
		c->ndet_sum += nd;
		if (opt.smooth) nd = smooth(dets, nd);
		double t2 = now_ms();

		if (!opt.quiet) {
			fprintf(c->flog, "frame %ld n=%d", sl->frame, nd);
			for (int j = 0; j < nd; j++)
				fprintf(c->flog, " | %s %.4f %.1f %.1f %.1f %.1f", dets[j].cls < g_nlabels ? g_labels[dets[j].cls] : "?",
				        dets[j].conf, dets[j].x1, dets[j].y1, dets[j].x2 - dets[j].x1, dets[j].y2 - dets[j].y1);
			fputc('\n', c->flog);
		}
		int fail = 0;
		if (opt.draw) {
			NV12 *cv = &c->cv; int W = c->W, H = c->H, ox = c->ox, oy = c->oy;
			const unsigned char *src = sl->in.va;
			for (int y = 0; y < H; y++) memcpy(cv->y + (size_t)(oy + y) * cv->stride + ox, src + (size_t)y * W, W);
			for (int y = 0; y < H / 2; y++)
				memcpy(cv->uv + (size_t)(oy / 2 + y) * cv->stride + ox, src + (size_t)W * H + (size_t)y * W, W);
			/* input slot can be reused now */
			pthread_mutex_lock(&g_mx); sl->state = SLOT_FREE; pthread_cond_broadcast(&g_cv); pthread_mutex_unlock(&g_mx);
			for (int j = 0; j < nd; j++) {
				int Y, U, V; color_of(dets[j].cls, &Y, &U, &V);
				int x1 = ox + (int)dets[j].x1, y1 = oy + (int)dets[j].y1, x2 = ox + (int)dets[j].x2, y2 = oy + (int)dets[j].y2;
				rect(cv, x1 & ~1, y1 & ~1, x2 & ~1, y2 & ~1, opt.thick + (opt.thick & 1), Y, U, V);
				char lab[64];
				snprintf(lab, sizeof lab, "%s %.2f", dets[j].cls < g_nlabels ? g_labels[dets[j].cls] : "?", dets[j].conf);
				int tw = (int)strlen(lab) * 12 + 6, ty = y1 - 20 >= oy ? y1 - 20 : y1;
				fill(cv, x1 & ~1, ty & ~1, (x1 + tw) & ~1, (ty + 20) & ~1, Y, U, V);
				text(cv, x1 + 4, ty + 3, lab, 2);
			}
			fail = write_full(c->frame_fd, c->canvas, (size_t)opt.out_w * opt.out_h * 3 / 2);
		} else {
			pthread_mutex_lock(&g_mx); sl->state = SLOT_FREE; pthread_cond_broadcast(&g_cv); pthread_mutex_unlock(&g_mx);
		}
		double t3 = now_ms();
		c->t_post += t2 - t1; c->t_draw += t3 - t2;
		c->frames++; want++;
		if (fail) {
			pthread_mutex_lock(&g_mx); c->post_failed = 1; pthread_cond_broadcast(&g_cv); pthread_mutex_unlock(&g_mx);
			break;
		}
		if (t3 - c->t_last >= 5000) {
			static long last_frames = 0;
			fprintf(stderr, "[yolo26_npu] frames=%ld fps(now)=%.1f fps(avg)=%.1f npu=%.1fms post=%.1fms draw+out=%.1fms dets/frame=%.1f\n",
			        c->frames, (c->frames - last_frames) * 1000.0 / (t3 - c->t_last), c->frames * 1000.0 / (t3 - c->t_start),
			        c->npu_ms, c->t_post / c->frames, c->t_draw / c->frames, (double)c->ndet_sum / c->frames);
			last_frames = c->frames;
			c->t_last = t3;
		}
	}
	return NULL;
}

/* ------------------------------------------------------------------ main */
int main(int argc, char **argv)
{
	parse_args(argc, argv);
	load_labels(opt.labels);
	/* The NPU libraries print messages (e.g. "WARNING: version check of VPU ignored!") to stdout,
	   which would corrupt the raw video stream. Keep the real stdout for frames only and send
	   everything printed to fd 1 to stderr instead. */
	int frame_fd = dup(1);
	dup2(2, 1);
	setvbuf(stdout, NULL, _IONBF, 0);
	signal(SIGINT, on_sig); signal(SIGTERM, on_sig); signal(SIGPIPE, SIG_IGN);
	FILE *flog = opt.log ? fopen(opt.log, "w") : stderr;
	if (!flog) { perror(opt.log); return 1; }

	HD_RESULT r;
	if ((r = vendor_npu_mem_init()) != HD_OK) { fprintf(stderr, "mem_init fail %d\n", r); return 1; }
	VENDOR_NPU_DEV_CFG dev_cfg = {0};
	if ((r = vendor_npu_dev_init(&dev_cfg)) != HD_OK) { fprintf(stderr, "dev_init fail %d\n", r); return 1; }

	/* ---- load model */
	FILE *fm = fopen(opt.model, "rb");
	if (!fm) { perror(opt.model); return 1; }
	fseek(fm, 0, SEEK_END); size_t msz = ALIGN_CEIL_4(ftell(fm)); fseek(fm, 0, SEEK_SET);
	MEM model = {0}, ronly = {0}, work = {0};
	if (mem_alloc(&model, "model", msz)) return 1;
	if (fread(model.va, 1, msz, fm) == 0) { fprintf(stderr, "read model failed\n"); return 1; }
	fclose(fm);
	vendor_npu_mem_cache_sync(model.va, model.size, VENDOR_NPU_MEM_DMA_BIDIRECTIONAL);

	VENDOR_NPU_MODEL_INFO mi = {0};
	mi.model_buf.pa = model.pa; mi.model_buf.va = (uintptr_t)model.va; mi.model_buf.size = model.size;
	if ((r = vendor_npu_dev_get(VENDOR_NPU_CFG_MODEL_INFO, &mi)) != HD_OK) { fprintf(stderr, "model_info fail %d\n", r); return 1; }
	if (mem_alloc(&ronly, "ronly", mi.proc_mem.buf[NPU_PROC_BUF_RONLYBUF].size) ||
	    mem_alloc(&work, "work", mi.proc_mem.buf[NPU_PROC_BUF_WORKBUF].size)) return 1;

	VENDOR_NPU_PROC_CFG pc = {0};
	pc.model_buf = mi.model_buf;
	pc.proc_mem.buf[NPU_PROC_BUF_RONLYBUF].pa = ronly.pa; pc.proc_mem.buf[NPU_PROC_BUF_RONLYBUF].va = (uintptr_t)ronly.va;
	pc.proc_mem.buf[NPU_PROC_BUF_RONLYBUF].size = ronly.size;
	pc.proc_mem.buf[NPU_PROC_BUF_WORKBUF].pa = work.pa; pc.proc_mem.buf[NPU_PROC_BUF_WORKBUF].va = (uintptr_t)work.va;
	pc.proc_mem.buf[NPU_PROC_BUF_WORKBUF].size = work.size;
	pc.plugin[NPU_PLUGIN_CPU] = vendor_ai_cpu1_get_engine();
	UINT32 pid = 0;
	VENDOR_NPU_NET_INFO ni = {0};
	if ((r = vendor_npu_net_open(&pid, &pc, &ni)) != HD_OK) { fprintf(stderr, "net_open fail %d\n", r); return 1; }
	if (ni.in_buf_cnt != 1 || ni.out_buf_cnt != 2) {
		fprintf(stderr, "model must have 1 input / 2 outputs (has %u / %u)\n", ni.in_buf_cnt, ni.out_buf_cnt);
		return 1;
	}
	if ((r = vendor_npu_net_start(pid)) != HD_OK) { fprintf(stderr, "net_start fail %d\n", r); return 1; }
	/* the NPU libraries install their own signal handlers during init; take them back */
	for (int s = 1; s < 32; s++) {
		struct sigaction old;
		if (s == SIGKILL || s == SIGSTOP || sigaction(s, NULL, &old)) continue;
		if (old.sa_handler != SIG_DFL && old.sa_handler != SIG_IGN && old.sa_handler != on_sig) {
			fprintf(stderr, "[yolo26_npu] NPU library installed a handler for signal %d (%s); restoring\n", s, strsignal(s));
			signal(s, (s == SIGINT || s == SIGTERM || s == SIGHUP || s == SIGQUIT) ? on_sig : SIG_DFL);
		}
	}
	signal(SIGINT, on_sig); signal(SIGTERM, on_sig); signal(SIGPIPE, SIG_IGN);

	/* ---- input geometry from the model */
	VENDOR_NPU_BUF ib = {0};
	vendor_npu_net_get(pid, ni.in_path_list[0], &ib);
	int W = ib.buf_info.dim[AI_DIM_W], H = ib.buf_info.dim[AI_DIM_H];
	size_t frame_sz = (size_t)W * H * 3 / 2;
	fprintf(stderr, "[yolo26_npu] tool %s, input %dx%d c=%u fmt=0x%08x\n", mi.tool_version, W, H,
	        ib.buf_info.dim[AI_DIM_C], ib.buf_info.fmt);

	/* ---- outputs: identify class / box by channel count */
	int oi_cls = -1, oi_box = -1, nc = 0, n = 0;
	VENDOR_NPU_BUF ob[2];
	for (UINT32 i = 0; i < 2; i++) {
		memset(&ob[i], 0, sizeof ob[i]);
		vendor_npu_net_get(pid, ni.out_path_list[i], &ob[i]);
		UINT32 *d = ob[i].buf_info.dim;
		fprintf(stderr, "[yolo26_npu] out%u path=0x%x dim(W,H,C,N)=%u,%u,%u,%u layout=%.8s fmt=0x%08x scale=%g zp=%d "
		        "ofs(L,C)=%llu,%llu size=%llu\n", i, ni.out_path_list[i], d[0], d[1], d[2], d[3], ob[i].buf_info.layout,
		        ob[i].buf_info.fmt, ob[i].quant.scale_ratio, ob[i].quant.zero_point,
		        (unsigned long long)ob[i].ofs[AI_OFS_L], (unsigned long long)ob[i].ofs[AI_OFS_C], (unsigned long long)ob[i].size);
		int ch = d[AI_DIM_C], len = d[AI_DIM_W] * d[AI_DIM_H];
		if (ch == 4) { oi_box = i; n = len; } else { oi_cls = i; nc = ch; }
	}
	if (oi_cls < 0 || oi_box < 0) { fprintf(stderr, "cannot identify class/box outputs\n"); return 1; }
	if (ob[oi_cls].buf_info.dim[AI_DIM_W] * ob[oi_cls].buf_info.dim[AI_DIM_H] != (UINT32)n) {
		fprintf(stderr, "class / box anchor count mismatch\n"); return 1;
	}
	if (opt.only_cls >= nc) { fprintf(stderr, "-k %d out of range (model has %d classes)\n", opt.only_cls, nc); return 1; }
	if (opt.ltrb && build_anchors(W, H, n)) {
		fprintf(stderr, "--ltrb: anchors for %dx%d (strides 8/16/32) do not match %d outputs\n", W, H, n); return 1;
	}
	fprintf(stderr, "[yolo26_npu] classes=%d anchors=%d labels=%d conf=%.2f iou=%.2f contain=%.2f smooth=%d only_cls=%d box=%s\n",
	        nc, n, g_nlabels, opt.conf, opt.iou, opt.contain, opt.smooth, opt.only_cls, opt.ltrb ? "ltrb" : "decoded");

	/* ---- two pipeline slots: each has its own input frame + output buffers */
	g_frame_sz = frame_sz;
	fcntl(0, F_SETPIPE_SZ, 1 << 20);   /* bigger stdin pipe: fewer wake-ups while reading 2.7 MB frames */
	for (int s = 0; s < NSLOT; s++) {
		char nm[16];
		snprintf(nm, sizeof nm, "input%d", s);
		if (mem_alloc(&g_slot[s].in, nm, frame_sz)) return 1;
		for (int i = 0; i < 2; i++) {
			snprintf(nm, sizeof nm, "out%d_%d", s, i);
			if (mem_alloc(&g_slot[s].out[i], nm, ob[i].size)) return 1;
		}
	}

	/* ---- draw canvas */
	CTX ctx = { .W = W, .H = H, .nc = nc, .n = n, .oi_cls = oi_cls, .oi_box = oi_box, .flog = flog, .frame_fd = frame_fd };
	for (int i = 0; i < 2; i++) ctx.ob[i] = ob[i];
	if (opt.draw) {
		if (opt.out_w < W || opt.out_h < H) { fprintf(stderr, "--draw size must be >= model input\n"); return 1; }
		ctx.canvas = malloc((size_t)opt.out_w * opt.out_h * 3 / 2);
		memset(ctx.canvas, 16, (size_t)opt.out_w * opt.out_h);
		memset(ctx.canvas + (size_t)opt.out_w * opt.out_h, 128, (size_t)opt.out_w * opt.out_h / 2);
		ctx.cv.y = ctx.canvas; ctx.cv.uv = ctx.canvas + (size_t)opt.out_w * opt.out_h;
		ctx.cv.w = opt.out_w; ctx.cv.h = opt.out_h; ctx.cv.stride = opt.out_w;
		ctx.ox = ((opt.out_w - W) / 2) & ~1; ctx.oy = ((opt.out_h - H) / 2) & ~1;
	}

	/* ---- stage 2 (post-process + draw + output) runs in its own thread */
	pthread_t th, thr;
	pthread_create(&th, NULL, post_thread, &ctx);
	pthread_create(&thr, NULL, reader_thread, NULL);

	/* ---- stage 1 (read + NPU) in this thread */
	UINT32 pri = VENDOR_AI_JOB_PRI(0), mask = VENDOR_AI_CORE_MASK_DEFAULT;
	double t_npu = 0;
	long frames = 0;
	ctx.t_start = now_ms();
	for (;;) {
		SLOT *sl = &g_slot[frames % NSLOT];
		pthread_mutex_lock(&g_mx);
		while (sl->state != SLOT_FILLED && !g_reader_eof && !g_stop && !ctx.post_failed) pthread_cond_wait(&g_cv, &g_mx);
		int filled = sl->state == SLOT_FILLED;
		pthread_mutex_unlock(&g_mx);
		if (!filled || g_stop || ctx.post_failed) break;

		double t0 = now_ms();
		VENDOR_NPU_BUF in = ib;
		in.sign = MAKEFOURCC('A', 'B', 'U', 'F');
		in.pa = sl->in.pa; in.va = (uintptr_t)sl->in.va; in.size = frame_sz;
		in.buf_info.dim[AI_DIM_W] = W; in.buf_info.dim[AI_DIM_H] = H; in.buf_info.dim[AI_DIM_C] = 2;
		in.ofs[AI_OFS_L] = W;
		in.buf_info.fmt = HD_VIDEO_PXLFMT_YUV420;
		if ((r = vendor_npu_net_set(pid, ni.in_path_list[0], &in)) != HD_OK) { fprintf(stderr, "set input fail %d\n", r); break; }
		for (int i = 0; i < 2; i++) {
			VENDOR_NPU_BUF o = ob[i];
			o.pa = sl->out[i].pa; o.va = (uintptr_t)sl->out[i].va; o.size = sl->out[i].size;
			vendor_npu_net_set(pid, ni.out_path_list[i], &o);
		}
		vendor_npu_net_set(pid, VENDOR_NPU_NET_PARAM_JOB_PRI, &pri);
		vendor_npu_net_set(pid, VENDOR_NPU_NET_PARAM_CORE_MASK, &mask);
		if ((r = vendor_npu_net_proc(pid)) != HD_OK) { fprintf(stderr, "proc fail %d\n", r); break; }
		for (int i = 0; i < 2; i++)
			vendor_npu_mem_cache_sync(sl->out[i].va, sl->out[i].size, VENDOR_NPU_MEM_DMA_FROM_DEVICE);
		t_npu += now_ms() - t0;

		pthread_mutex_lock(&g_mx);
		sl->frame = frames; sl->state = SLOT_READY;
		ctx.npu_ms = t_npu / (frames + 1);
		pthread_cond_broadcast(&g_cv);
		pthread_mutex_unlock(&g_mx);
		frames++;
	}
	pthread_mutex_lock(&g_mx);
	ctx.input_done = 1;
	if (ctx.post_failed) g_stop = 1;          /* unblock the reader */
	pthread_cond_broadcast(&g_cv);
	pthread_mutex_unlock(&g_mx);
	pthread_join(th, NULL);
	if (ctx.post_failed || g_stop) { g_stop = 1; pthread_mutex_lock(&g_mx); pthread_cond_broadcast(&g_cv); pthread_mutex_unlock(&g_mx); }
	if (!g_reader_eof) { g_stop = 1; close(0); }
	pthread_join(thr, NULL);

	double t = now_ms();
	if (g_sig) fprintf(stderr, "[yolo26_npu] stopped by signal %d\n", g_sig);
	if (ctx.frames)
		fprintf(stderr, "[yolo26_npu] done: frames=%ld fps=%.1f read=%.1fms npu=%.1fms post=%.1fms draw+out=%.1fms dets/frame=%.1f\n",
		        ctx.frames, ctx.frames * 1000.0 / (t - ctx.t_start), g_t_read / ctx.frames, t_npu / (frames ? frames : 1),
		        ctx.t_post / ctx.frames, ctx.t_draw / ctx.frames, (double)ctx.ndet_sum / ctx.frames);

	vendor_npu_net_stop(pid);
	vendor_npu_net_close(pid);
	for (int s = 0; s < NSLOT; s++) { mem_free(&g_slot[s].in); mem_free(&g_slot[s].out[0]); mem_free(&g_slot[s].out[1]); }
	mem_free(&work); mem_free(&ronly); mem_free(&model);
	vendor_npu_dev_uninit();
	vendor_npu_mem_uninit();
	free(ctx.canvas);
	if (flog != stderr) fclose(flog);
	return 0;
}
