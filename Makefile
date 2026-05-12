# hoomd-nucleus — one-shot install + maintenance Makefile
#
# Typical use:
#   make help        list everything
#   make all         standard install (~5 min): conda env + nucleus + plugin
#   make all-fast    perf install (~35 min): the above + HOOMD recompiled native
#   make rebuild     fast post-branch-switch: rebuild plugin + pip
#   make doctor      verify the env is healthy
#   make bench       run the perf bench (~2 min single replicate)
#
# Designed to be invoked from any machine (laptop, workstation, cluster). No
# need to activate the conda env first — every command uses the env's python
# via its absolute path.

# --- Knobs the user can override on the command line ------------------------
ENV_NAME      ?= hoomd-nucleus-env
# HOOMD source version to clone when `make hoomd-fast` runs. Must match the
# version pinned in environment.yml so the conda install and the recompiled
# .so files agree. Override with HOOMD_VERSION=6.1.1 (or 7.0.1) on cmdline.
HOOMD_VERSION ?= 7.0.1
# CPU code-gen target for the from-source HOOMD build.
#   native     -> use every instruction set this CPU supports (fastest).
#   x86-64-v3  -> portable to any AVX2/FMA CPU since ~2015 (Haswell+).
# Use x86-64-v3 on a cluster whose login and compute nodes differ; native
# on a single machine you also compile on.
MARCH         ?= native
# Where to clone the HOOMD source. Override to put it on a fast disk.
HOOMD_SRC     ?= $(HOME)/src/hoomd-blue

SHELL := /bin/bash

# --- Conda/mamba detection (no activation required) -------------------------
# Look for the *binary*, not the shell function wrapper, so Make's
# non-interactive shell can invoke it. Tries the common install paths in
# order: miniforge3 (recommended) > miniconda3 > anaconda3 > /opt/conda.
# Override CONDA_BIN=/path/to/mamba on cmdline if your install is elsewhere.
CONDA_BIN ?= $(shell \
  for p in $$HOME/miniforge3/bin/mamba   $$HOME/miniforge3/bin/conda \
           $$HOME/miniconda3/bin/mamba   $$HOME/miniconda3/bin/conda \
           $$HOME/anaconda3/bin/mamba    $$HOME/anaconda3/bin/conda \
           /opt/miniforge3/bin/mamba    /opt/miniforge3/bin/conda \
           /opt/conda/bin/mamba         /opt/conda/bin/conda \
           /opt/miniconda3/bin/mamba    /opt/miniconda3/bin/conda; do \
    [ -x "$$p" ] && echo "$$p" && exit 0; \
  done; \
  command -v mamba 2>/dev/null || command -v micromamba 2>/dev/null || command -v conda 2>/dev/null)
ifeq ($(CONDA_BIN),)
$(error No mamba/micromamba/conda binary found. Install miniforge first: \
  https://github.com/conda-forge/miniforge#install)
endif
# Derive the conda base prefix from CONDA_BIN's location (always
# <base>/bin/<binary> by conda/miniforge convention). Works around the
# mamba 1.x quirk where `mamba info --base` writes to stderr.
MAMBA_BASE := $(patsubst %/,%,$(dir $(patsubst %/,%,$(dir $(CONDA_BIN)))))
ENV_PREFIX := $(MAMBA_BASE)/envs/$(ENV_NAME)
PYTHON     := $(ENV_PREFIX)/bin/python

.PHONY: help env install plugin hoomd-fast all all-fast rebuild doctor bench \
        clean clean-plugin clean-hoomd

# --- Help -------------------------------------------------------------------
help:
	@echo ""
	@echo "  hoomd-nucleus install & maintenance"
	@echo ""
	@echo "  Standard install (5 min, stock conda HOOMD, SSE3-only):"
	@echo "    make all"
	@echo ""
	@echo "  Performance install (35 min, recompiles HOOMD with -march=$(MARCH)):"
	@echo "    make all-fast"
	@echo ""
	@echo "  Individual targets:"
	@echo "    env          create or update the conda env from environment.yml"
	@echo "    install      pip install -e .  (nucleus, editable)"
	@echo "    plugin       build & install the hoomd_ellipsoid C++ plugin"
	@echo "    hoomd-fast   clone + recompile HOOMD from source into the env"
	@echo "    rebuild      fast post-branch-switch: pip + plugin (~30 s)"
	@echo "    doctor       env health check"
	@echo "    bench        run perf/bench.py (single replicate, ~2 min)"
	@echo "    clean        wipe plugin build artefacts"
	@echo "    clean-plugin same as clean"
	@echo "    clean-hoomd  wipe the HOOMD source clone"
	@echo ""
	@echo "  Variables (export or pass on cmdline):"
	@echo "    ENV_NAME      = $(ENV_NAME)"
	@echo "    HOOMD_VERSION = $(HOOMD_VERSION)         (e.g. 6.1.1 or 7.0.1)"
	@echo "    MARCH         = $(MARCH)         (use x86-64-v3 on a heterogeneous cluster)"
	@echo "    HOOMD_SRC     = $(HOOMD_SRC)"
	@echo "    CONDA_BIN     = $(CONDA_BIN)"
	@echo "    MAMBA_BASE    = $(MAMBA_BASE)"
	@echo ""
	@echo "  Cluster tips:"
	@echo "    1. Run 'make hoomd-fast' on a compute node (not the login node)"
	@echo "       so -march=native picks the right instruction set."
	@echo "    2. If your cluster nodes are heterogeneous, use"
	@echo "       'make hoomd-fast MARCH=x86-64-v3' for a portable binary."
	@echo "    3. On clusters without internet on compute nodes, run 'make env'"
	@echo "       and 'make hoomd-fast' first on a login node (or any node with"
	@echo "       net access), then move the cloned source dir if needed."
	@echo ""

# --- Conda env --------------------------------------------------------------
# Idempotent: creates if missing, updates if present. Uses environment.yml at
# the repo root as the single source of truth for dependencies.
env:
	@echo "[env] $(ENV_NAME) -> $(ENV_PREFIX)"
	@if $(CONDA_BIN) env list | grep -qE "^$(ENV_NAME)[[:space:]]+|/$(ENV_NAME)$$"; then \
	    echo "[env] env exists, updating from environment.yml..."; \
	    $(CONDA_BIN) env update -n $(ENV_NAME) -f environment.yml; \
	else \
	    echo "[env] creating env from environment.yml..."; \
	    $(CONDA_BIN) env create -n $(ENV_NAME) -f environment.yml; \
	fi
	@echo "[env] ready."

# --- Nucleus package (editable; survives branch switches) -------------------
# `pip install -e .` registers a .pth pointer to src/nucleus, so once it has
# been run any code change to src/ is picked up immediately, including after
# `git checkout`. Re-running it is cheap (~5 s) and idempotent.
install:
	$(PYTHON) -m pip install --no-build-isolation -e .

# --- C++ plugin (hoomd_ellipsoid: EllipsoidConfinement + SphericalWallLJ) ---
# Incremental build by default. Use `make clean plugin` for a fresh build.
plugin:
	cd plugin && PATH="$(ENV_PREFIX)/bin:$$PATH" ./build.sh

# --- HOOMD-blue recompiled with native CPU code-gen -------------------------
# Delegates to scripts/build_hoomd.sh so the Makefile stays readable.
hoomd-fast:
	@bash scripts/build_hoomd.sh "$(ENV_PREFIX)" "$(HOOMD_VERSION)" "$(MARCH)" "$(HOOMD_SRC)"

# --- Composite targets ------------------------------------------------------
all: env install plugin
	@echo ""
	@echo "[all] standard install complete."
	@echo "      For ~30-50% more on the MD step, also run: make hoomd-fast"
	@echo "      Verify with: make doctor"

all-fast: env install hoomd-fast plugin
	@echo ""
	@echo "[all-fast] performance install complete."
	@echo "      Verify with: make doctor"

# `rebuild` is the right thing to run right after `git checkout <branch>`:
# the editable nucleus install re-points at the new src/, and the plugin .so
# is rebuilt to match the branch's plugin/ sources. ~30 s total.
rebuild: install plugin
	@echo "[rebuild] post-branch-switch refresh done."

# --- Diagnostics ------------------------------------------------------------
doctor:
	@echo "ENV_PREFIX: $(ENV_PREFIX)"
	@printf "Python:     "; $(PYTHON) --version 2>&1
	@printf "HOOMD:      "; $(PYTHON) -c "import hoomd; print(hoomd.version.version, '|', hoomd.version.compile_flags)" 2>&1
	@printf "Plugin:     "; $(PYTHON) -c "from hoomd_ellipsoid import EllipsoidConfinement, SphericalWallLJ; print('OK (EllipsoidConfinement + SphericalWallLJ both importable)')" 2>&1
	@printf "nucleus:    "; $(PYTHON) -c "import nucleus; print(nucleus.__file__)" 2>&1
	@printf "mpi4py:     "; $(PYTHON) -c "from mpi4py import MPI; print('size=', MPI.COMM_WORLD.Get_size(), 'rank=', MPI.COMM_WORLD.Get_rank())" 2>&1

# --- Benchmark --------------------------------------------------------------
bench:
	@PYTHONPATH="$(PWD)/src" $(PYTHON) perf/bench.py --label make-bench

# --- Cleanup ----------------------------------------------------------------
clean: clean-plugin

clean-plugin:
	rm -rf plugin/build
	@echo "[clean-plugin] plugin/build/ wiped"

clean-hoomd:
	rm -rf $(HOOMD_SRC)
	@echo "[clean-hoomd] $(HOOMD_SRC) wiped (will be re-cloned on next make hoomd-fast)"
