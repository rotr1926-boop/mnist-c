#include "pgm.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *err, size_t errsz, const char *msg)
{
    if (err != NULL && errsz > 0) {
        snprintf(err, errsz, "%s", msg);
    }
}

static int is_ws(uint8_t c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

/* Read the next whitespace-separated token, skipping '#' comments.
 * Returns 1 on success, 0 at end of input, -1 if the token is too long. */
static int next_token(const uint8_t *buf, size_t len, size_t *pos,
                      char *tok, size_t cap)
{
    size_t i = *pos;
    for (;;) {
        while (i < len && is_ws(buf[i])) {
            i++;
        }
        if (i < len && buf[i] == '#') {
            while (i < len && buf[i] != '\n') {
                i++;
            }
            continue;
        }
        break;
    }
    if (i >= len) {
        *pos = i;
        return 0;
    }
    size_t n = 0;
    while (i < len && !is_ws(buf[i]) && buf[i] != '#') {
        if (n + 1 >= cap) {
            return -1;
        }
        tok[n++] = (char)buf[i++];
    }
    tok[n] = '\0';
    *pos = i;
    return 1;
}

static int parse_uint_token(const char *tok, long *out)
{
    if (tok[0] == '\0' || tok[0] == '-' || tok[0] == '+') {
        return 0;
    }
    char *end = NULL;
    long v = strtol(tok, &end, 10);
    if (end == tok || *end != '\0' || v < 0 || v > 2147483647L) {
        return 0;
    }
    *out = v;
    return 1;
}

int pgm_parse(const uint8_t *buf, size_t len, PgmImage *out,
              char *err, size_t errsz)
{
    memset(out, 0, sizeof(*out));
    if (buf == NULL) {
        set_err(err, errsz, "null PGM buffer");
        return 0;
    }
    size_t pos = 0;
    char tok[64];
    int r = next_token(buf, len, &pos, tok, sizeof(tok));
    if (r != 1) {
        set_err(err, errsz, "missing PGM magic");
        return 0;
    }
    int binary;
    if (strcmp(tok, "P5") == 0) {
        binary = 1;
    } else if (strcmp(tok, "P2") == 0) {
        binary = 0;
    } else {
        set_err(err, errsz, "unsupported PGM format (need P5 or P2)");
        return 0;
    }
    long vals[3];
    for (int k = 0; k < 3; k++) {
        r = next_token(buf, len, &pos, tok, sizeof(tok));
        if (r != 1 || !parse_uint_token(tok, &vals[k])) {
            set_err(err, errsz, "invalid PGM header");
            return 0;
        }
    }
    long w = vals[0], h = vals[1], maxval = vals[2];
    if (w != PGM_SIDE || h != PGM_SIDE) {
        set_err(err, errsz, "PGM must be exactly 28x28 pixels");
        return 0;
    }
    if (maxval != 255) {
        set_err(err, errsz, "PGM maxval must be 255");
        return 0;
    }
    if (binary) {
        if (pos >= len || !is_ws(buf[pos])) {
            set_err(err, errsz, "missing PGM raster separator");
            return 0;
        }
        pos++; /* exactly one whitespace byte after maxval */
        if (len - pos != PGM_PIXELS) {
            set_err(err, errsz, "PGM raster size mismatch (need 784 bytes)");
            return 0;
        }
        memcpy(out->pixels, buf + pos, PGM_PIXELS);
        return 1;
    }
    for (int i = 0; i < PGM_PIXELS; i++) {
        r = next_token(buf, len, &pos, tok, sizeof(tok));
        long v = 0;
        if (r != 1 || !parse_uint_token(tok, &v) || v > 255) {
            set_err(err, errsz, "invalid or missing PGM pixel value");
            return 0;
        }
        out->pixels[i] = (uint8_t)v;
    }
    /* Reject trailing non-whitespace content. */
    for (;;) {
        r = next_token(buf, len, &pos, tok, sizeof(tok));
        if (r == 0) {
            break;
        }
        if (r < 0 || tok[0] != '#') {
            set_err(err, errsz, "trailing data after PGM pixels");
            return 0;
        }
    }
    return 1;
}

int pgm_load(const char *path, PgmImage *out, char *err, size_t errsz)
{
    memset(out, 0, sizeof(*out));
    if (path == NULL || path[0] == '\0') {
        set_err(err, errsz, "empty PGM path");
        return 0;
    }
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        if (err != NULL && errsz > 0) {
            snprintf(err, errsz, "cannot open '%s'", path);
        }
        return 0;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        set_err(err, errsz, "cannot seek PGM file");
        fclose(f);
        return 0;
    }
    long end = ftell(f);
    if (end < 0) {
        set_err(err, errsz, "cannot size PGM file");
        fclose(f);
        return 0;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        set_err(err, errsz, "cannot seek PGM file");
        fclose(f);
        return 0;
    }
    size_t len = (size_t)end;
    uint8_t *buf = malloc(len > 0 ? len : 1);
    if (buf == NULL) {
        set_err(err, errsz, "out of memory");
        fclose(f);
        return 0;
    }
    if (len > 0 && fread(buf, 1, len, f) != len) {
        set_err(err, errsz, "short read on PGM file");
        free(buf);
        fclose(f);
        return 0;
    }
    fclose(f);
    int ok = pgm_parse(buf, len, out, err, errsz);
    free(buf);
    return ok;
}
