# cmol.mk — libcmol's sources and flags, for any build that compiles them:
# our own Makefile, an application, a kernel.
#
#   CMOL_ROOT := path/to/libcmol       # before including; default: this dir
#   CMOL_PLATFORM := none              # optional switches, see below
#   include $(CMOL_ROOT)/cmol.mk
#   ... compile $(CMOL_SRCS) with $(CMOL_CFLAGS), link with $(CMOL_LIBS)
#
# Switches (set before including, or on the command line):
#   CMOL_PLATFORM  posix  everything below on (default)
#                  none   everything below off: bare metal, WASM
#   CMOL_FILES   1/0  cmol_load() from a path (mmap), sessions saved by path.
#                     Off: these return CMOL_ERR_UNSUPPORTED; use
#                     cmol_load_buffer(), cmol_session_save()
#   CMOL_THREADS 1/0  lock the session pool with a pthread mutex.  Off: call
#                     libcmol from one thread at a time
#   CMOL_CLOCK   1/0  time() for seed = 0.  Off: pass your own random seed, or
#                     replies repeat after every restart
#   CMOL_CHAT    1/0  chat, tool-call and thinking formats (cmol_chat.h).  On
#                     by default on every platform
# A switched-off feature adds -DCMOL_NO_<FEATURE>; the same defines work with
# the single header.
#
# Defines:
#   CMOL_SRCS    the one file to compile (it includes the others)
#   CMOL_DEPS    everything it is built from, for dependency rules
#   CMOL_CFLAGS  include path and feature defines
#   CMOL_LIBS    libraries to link

ifndef CMOL_ROOT
  CMOL_ROOT := $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))
endif
_CMOL_PREFIX := $(if $(filter .,$(CMOL_ROOT)),,$(CMOL_ROOT)/)

CMOL_PLATFORM ?= posix
ifeq ($(CMOL_PLATFORM),posix)
  _CMOL_DEFAULT := 1
else ifeq ($(CMOL_PLATFORM),none)
  _CMOL_DEFAULT := 0
else
  $(error CMOL_PLATFORM must be posix or none, not '$(CMOL_PLATFORM)')
endif
CMOL_FILES   ?= $(_CMOL_DEFAULT)
CMOL_THREADS ?= $(_CMOL_DEFAULT)
CMOL_CLOCK   ?= $(_CMOL_DEFAULT)
CMOL_CHAT    ?= 1

CMOL_SRCS   := $(_CMOL_PREFIX)src/cmol.c
CMOL_DEPS   := $(wildcard $(_CMOL_PREFIX)src/*.c $(_CMOL_PREFIX)src/*.h $(_CMOL_PREFIX)include/*.h)
CMOL_CFLAGS := -I$(_CMOL_PREFIX)include
CMOL_LIBS   := -lm

ifneq ($(CMOL_FILES),1)
  CMOL_CFLAGS += -DCMOL_NO_FILES
endif
ifneq ($(CMOL_CHAT),1)
  CMOL_CFLAGS += -DCMOL_NO_CHAT
endif
ifneq ($(CMOL_CLOCK),1)
  CMOL_CFLAGS += -DCMOL_NO_CLOCK
endif
ifeq ($(CMOL_THREADS),1)
  CMOL_LIBS += -lpthread
else
  CMOL_CFLAGS += -DCMOL_NO_THREADS
endif
