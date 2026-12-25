# mnist-c: CNN from scratch in C11, CLI + SDL2 drawing GUI.
CC ?= cc

WARN := -std=c11 -Wall -Wextra -Wpedantic
CFLAGS ?= -O3 -g
# Keep absolute build directory paths out of debug info / binaries.
CFLAGS += -ffile-prefix-map=$(CURDIR)=.
CPPFLAGS += -Isrc
LDLIBS := -lm

# OpenMP is auto-detected and enabled when the compiler supports it.
# Disable explicitly with: make OPENMP=0
OPENMP ?= 1
ifeq ($(OPENMP),1)
OMP_OK := $(shell printf 'int main(void){return 0;}\n' | $(CC) -fopenmp -x c - -o /dev/null >/dev/null 2>&1 && echo 1)
ifeq ($(OMP_OK),1)
CFLAGS += -fopenmp
LDLIBS += -fopenmp
endif
endif

# SDL2 for the drawing GUI.
SDL_CFLAGS := $(shell pkg-config --cflags sdl2 2>/dev/null)
SDL_LIBS := $(shell pkg-config --libs sdl2 2>/dev/null)
HAVE_SDL := $(shell pkg-config --exists sdl2 2>/dev/null && echo 1 || echo 0)

BUILD := build
BIN := $(BUILD)/mnist-c
GUIBIN := $(BUILD)/mnist-c-gui
TESTBIN := $(BUILD)/test_core
EVALBIN := $(BUILD)/eval-preprocess

CORE_SRC := src/cnn.c src/idx.c src/pgm.c src/preprocess.c src/rng.c
CORE_OBJ := $(CORE_SRC:src/%.c=$(BUILD)/%.o)
CLI_OBJ := $(BUILD)/cli.o
GUI_OBJ := $(BUILD)/gui.o
TEST_OBJ := $(BUILD)/test_core.o
EVAL_OBJ := $(BUILD)/eval_preprocess.o

SAN_FLAGS := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

.PHONY: all gui tools test test-run test-san clean demo

all: $(BIN)

gui: $(GUIBIN)

ifeq ($(HAVE_SDL),0)
$(GUIBIN):
	@echo "error: SDL2 not found via pkg-config (install libsdl2-dev)" >&2
	@exit 1
else
$(GUIBIN): $(CORE_OBJ) $(GUI_OBJ)
	$(CC) $(CFLAGS) $(EXTRA_CFLAGS) $(LDFLAGS) $(EXTRA_LDFLAGS) -o $@ $^ $(LDLIBS) $(SDL_LIBS)
endif

$(BIN): $(CORE_OBJ) $(CLI_OBJ)
	$(CC) $(CFLAGS) $(EXTRA_CFLAGS) $(LDFLAGS) $(EXTRA_LDFLAGS) -o $@ $^ $(LDLIBS)

$(TESTBIN): $(CORE_OBJ) $(TEST_OBJ)
	$(CC) $(CFLAGS) $(EXTRA_CFLAGS) $(LDFLAGS) $(EXTRA_LDFLAGS) -o $@ $^ $(LDLIBS)

$(EVALBIN): $(CORE_OBJ) $(EVAL_OBJ)
	$(CC) $(CFLAGS) $(EXTRA_CFLAGS) $(LDFLAGS) $(EXTRA_LDFLAGS) -o $@ $^ $(LDLIBS)

tools: $(EVALBIN)

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(WARN) $(CFLAGS) $(EXTRA_CFLAGS) $(SDL_CFLAGS) $(CPPFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/test_core.o: tests/test_core.c | $(BUILD)
	$(CC) $(WARN) $(CFLAGS) $(EXTRA_CFLAGS) $(CPPFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/eval_preprocess.o: tools/eval_preprocess.c | $(BUILD)
	$(CC) $(WARN) $(CFLAGS) $(EXTRA_CFLAGS) $(CPPFLAGS) -MMD -MP -c $< -o $@

$(BUILD):
	mkdir -p $@

-include $(wildcard $(BUILD)/*.d)

ifeq ($(HAVE_SDL),1)
TEST_GUI_DEP := $(GUIBIN)
endif

# Unit tests (C) and integration tests (Python stdlib).
test-run: $(BIN) $(TESTBIN) $(EVALBIN) $(TEST_GUI_DEP)
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ./$(TESTBIN)
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 BIN_DIR=$(BUILD) python3 tests/integration.py

test: test-run

# Same test suite built with AddressSanitizer + UndefinedBehaviorSanitizer
# (LeakSanitizer is active through ASan) in build/san/.
test-san:
	$(MAKE) BUILD=build/san EXTRA_CFLAGS="$(SAN_FLAGS)" EXTRA_LDFLAGS="-fsanitize=address,undefined" test-run

demo: $(BIN) $(if $(HAVE_SDL),$(GUIBIN))
	bash scripts/make-screenshots.sh

clean:
	rm -rf build
