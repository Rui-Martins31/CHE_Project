#WISDM:
#gcc -D K=3 -D DT=1 -D NUM_FEATURES=43 -D SCENARIO_FEATURES=1 -D READ=4 -D TRAIN_PATH=\"..\\data\\wisdm\\train2_norm.dat\" -D TEST_PATH=\"..\\data\\wisdm\\test2_notnorm.dat\" -D DIMEM=0 -D VERIFY=0 -D STREAMING=1 -O2 -Wall -Wextra -std=gnu99 src\knn.c src\utils.c src\timer.c src\io.c src\features.c src\main.c -I..\data\wisdm -o harknn -lm
#
#PAMAP2:
#gcc -D K=3 -D DT=1 NUM_FEATURES=90 -D SCENARIO_FEATURES=2 -D READ=4 -D TRAIN_PATH=\"..\\data\\pamap2\\train2_norm.dat\" -D TEST_PATH=\"..\\data\\pamap2\\test2_notnorm.dat\" -D DIMEM=0 -D VERIFY=0 -D STREAMING=1 -O2 -Wall -Wextra -std=gnu99 src\knn.c src\utils.c src\timer.c src\io.c src\features.c src\main.c -I..\data\wisdm -o harknn -lm
#

# the following definitions are passed through gcc parameters

#define DT 2 or 1
#define READ 4 or 2
#define SPECIALIZED 1 or 0
#define MATH_TYPE 1
#define DIST_METHOD 1
#define USE_SQRT 1 or 0
#define DIMEM 0
#define VERIFY 0
#define STREAMING 1
#define K 3
#define TIMING 0
#define NORMALIZE 1
#define SCENARIO_FEATURES 1 or 2
#define NUM_FEATURES 43 or 90

# Path to the datasets (absolute, so the binary can run from any directory).
# Not $(abspath ...): with mingw32-make 4.4.1 that build crashes when reading the data.
DATA_DIR ?= $(CURDIR)/../data

#variable can be overridden: wisdm or papmap2
SCENARIO ?= wisdm
K ?= 3
# 1: double; 2: float; low precision: 3: FP16; 4: BF16; 5: FP8 E4M3; 6: FP8 E5M2; 7: FP4 E2M1
# (3 to 7 need the libraries downloaded by scripts/get_lowprec_libs.py)
DT ?= 1
# only for DT = 3 to 7. 1: pure, all arithmetic in the format; 2: mixed, features in the format and arithmetic in float
LP_KERNEL ?= 1
# only for DT = 7. 1: features rescaled from [0, 1] to [-6, 6] before the conversion; 0: not rescaled
LP_RESCALE ?= 0
SPECIALIZED ?= 1
USE_SQRT ?= 1
# 1: sqrtf when DT=2 (float); 0: always sqrt (double)
MATH_TYPE ?= 1

READ ?= 4

# 1: compare the classes with key-READ1-k$(K).dat (needs STREAMING=0, which stores the classes)
VERIFY ?= 0
# 1: normalize each instance inside the classification loop; 0: normalize all before
STREAMING ?= 1

# Instances classified per pass over the training set. 1: streaming (one at a time,
# as in the original). >1: batching experiment, breaks the streaming scenario.
KNN_BATCH ?= 1
# 1: transposed training set + "omp simd" across training points
KNN_SIMD ?= 0
# 1: split each instance's training points across OpenMP threads
KNN_OMP_THREADS ?= 1
# training points whose distances are computed together
KNN_BLOCK ?= 256

#compiler optimizations
OPT ?= -O2

# to work in Windows and Linux
ifeq ($(OS),Windows_NT)
	RM = del
	RMFLAGS = /Q
	EXE = .exe
	PATH_SEP = \\
else
	RM = rm
	RMFLAGS = -f
	EXE =
	PATH_SEP = /
endif

#scenario options
ifeq ($(SCENARIO),wisdm)
HARKNNDATASET = $(DATA_DIR)$(PATH_SEP)wisdm
NUM_FEATURES = 43
SCENARIO_FEATURES = 1
else
HARKNNDATASET = $(DATA_DIR)$(PATH_SEP)pamap2
NUM_FEATURES = 90
SCENARIO_FEATURES = 2
endif
INCLUDES = $(HARKNNDATASET)

echo1:
	@echo $(DATA_DIR)
echo2:
	@echo $(HARKNNDATASET)
echo3:
	@echo $(INCLUDES)
	
ifeq ($(READ),3)
TRAIN_PATH = '$(HARKNNDATASET)$(PATH_SEP)train2_notnorm.dat'
TEST_PATH = '$(HARKNNDATASET)$(PATH_SEP)test2_notnorm.dat'
else ifeq ($(READ),4)
TRAIN_PATH = '$(HARKNNDATASET)$(PATH_SEP)train2_norm.dat'
TEST_PATH = '$(HARKNNDATASET)$(PATH_SEP)test2_notnorm.dat'
endif

SRC_DIR = src
OBJ_DIR = build
BIN_DIR = bin
RUN_DIR = run
CURRENT_DIR = .$(PATH_SEP)
PROGNAME = harknn$(EXE)
TARGET = $(BIN_DIR)$(PATH_SEP)$(PROGNAME)

CC = gcc
CFLAGS = $(OPT) \
	-fopenmp \
	-I$(INCLUDES) \
	-Wall -Wextra -std=gnu99 \
	-D K=$(K) \
	-D DT=$(DT) \
	-D LP_KERNEL=$(LP_KERNEL) \
	-D LP_RESCALE=$(LP_RESCALE) \
	-D SPECIALIZED=$(SPECIALIZED) \
	-D MATH_TYPE=$(MATH_TYPE) \
	-D DIST_METHOD=1 \
	-D USE_SQRT=$(USE_SQRT) \
	-D NUM_FEATURES=$(NUM_FEATURES) \
	-D SCENARIO_FEATURES=$(SCENARIO_FEATURES) \
	-D READ=$(READ) -D DIMEM=0 -D VERIFY=$(VERIFY) -D STREAMING=$(STREAMING) -D NORMALIZE=1 \
	-D KNN_BATCH=$(KNN_BATCH) \
	-D KNN_SIMD=$(KNN_SIMD) -D KNN_OMP_THREADS=$(KNN_OMP_THREADS) -D KNN_BLOCK=$(KNN_BLOCK) \
	-D TRAIN_PATH=\"$(TRAIN_PATH)\" \
	-D TEST_PATH=\"$(TEST_PATH)\"

# Rescaled features can fall exactly halfway between two FP4 values, so the last bit of
# the normalization (features.c) matters. Every file and the link need both flags: -Ofast
# changes the division of the normalization, and with only -fno-fast-math and -flto GCC
# uses FMA for the rescaling, although lowprec.cpp has -ffp-contract=off.
# strip: in cmd, "set LP_RESCALE=0 && make ..." leaves a space after the 0.
ifneq ($(strip $(LP_RESCALE)),0)
CFLAGS += -fno-fast-math -ffp-contract=off
endif

LDFLAGS = -lm -fopenmp

# Low-precision kernels: one C++ file, compiled to an object next to the program.
# Whatever OPT says, it is built without -ffast-math, FMA contraction and excess precision,
# so that every operation is rounded to the format and the classes do not depend on OPT.
ifneq ($(filter 3 4 5 6 7,$(DT)),)
LP_OBJ = $(TARGET).lowprec.o
# -mno-daz-ftz: linking with -Ofast would make the program treat subnormals as zero
LDFLAGS += -lstdc++ $(LP_SAFE) -mno-daz-ftz
endif
# MinGW-w64: the stack is only 16-byte aligned, so AVX registers must be saved with unaligned moves
ifeq ($(OS),Windows_NT)
LP_SAFE = -Wa,-muse-unaligned-vector-move
endif
CXXFLAGS = $(filter-out -std=gnu99,$(CFLAGS)) -std=gnu++17 \
	-fno-fast-math -ffp-contract=off -fexcess-precision=16 $(LP_SAFE) \
	-isystem third_party/eigen -isystem third_party/ml_dtypes
BUILD_LP = $(if $(LP_OBJ),g++ $(CXXFLAGS) $(1) -c src/lowprec.cpp -o $(LP_OBJ))

PROFILING_FLAGS = -g -pg
# MinGW-w64: with PIE/ASLR gprof reports an empty profile
ifeq ($(OS),Windows_NT)
PROFILING_FLAGS += -no-pie
endif
PROFILING = gprof -b

#SRCS = knn.c utils.c timer.c io.c features.c main.c
SRCS = 	$(SRC_DIR)$(PATH_SEP)knn.c $(SRC_DIR)$(PATH_SEP)utils.c \
		$(SRC_DIR)$(PATH_SEP)timer.c $(SRC_DIR)$(PATH_SEP)io.c \
		$(SRC_DIR)$(PATH_SEP)features.c $(SRC_DIR)$(PATH_SEP)main.c
#OBJS = $(SRCS:.c=.o)
OBJS = $(patsubst $(SRC_DIR)$(PATH_SEP)%.c, $(OBJ_DIR)$(PATH_SEP)%.o, $(SRCS))

.PHONY: all clean cleanall comp run comprofiling runprofiling

# "all" and "run" always rebuild: make cannot see that K, DT or another variable changed
all: comp

# bin/, build/ and run/ are not in git: create them when missing
# ("| dir" = only needs the folder to exist, its timestamp is ignored).
# run/ is created in runprofiling instead, because "run" is also a target name.
$(BIN_DIR) $(OBJ_DIR):
	mkdir $@

$(TARGET): $(OBJS) | $(BIN_DIR)
	$(call BUILD_LP)
	$(CC) $(CFLAGS) -o $@ $^ $(LP_OBJ) $(LDFLAGS)

$(OBJ_DIR)$(PATH_SEP)%.o: $(SRC_DIR)$(PATH_SEP)%.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	$(RM) $(RMFLAG) $(OBJS)

cleanall: clean
	$(RM) $(RMFLAG) $(TARGET) $(TARGET).lowprec.o $(BIN_DIR)$(PATH_SEP)gmon.out

comp: | $(BIN_DIR)
	$(call BUILD_LP)
	$(CC) $(CFLAGS) $(SRCS) $(LP_OBJ) -o $(TARGET) $(LDFLAGS)

run: comp
	$(CURRENT_DIR)$(TARGET)
	
comprofiling: | $(BIN_DIR)
	$(call BUILD_LP,$(PROFILING_FLAGS))
	$(CC) $(CFLAGS) $(SRCS) $(LP_OBJ) -o $(TARGET) $(LDFLAGS) $(PROFILING_FLAGS)

runprofiling: comprofiling
	$(if $(wildcard $(RUN_DIR)),,mkdir $(RUN_DIR))
	cd $(RUN_DIR) && \
	"..$(PATH_SEP)$(BIN_DIR)$(PATH_SEP)$(PROGNAME)" && \
	$(PROFILING) "..$(PATH_SEP)$(BIN_DIR)$(PATH_SEP)$(PROGNAME)"