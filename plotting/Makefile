# Define the compiler and the ROOT flags.
CXX = g++
ROOTCFLAGS = $(shell root-config --cflags)
CXXFLAGS ?= -O2 -g -Wall -Wextra -Wno-unused-parameter
LIBS = $(shell root-config --libs)

# Build one program for each .cc file.
SRCS = $(wildcard *.cc)
PRGS = $(patsubst %.cc,%,$(SRCS))

.PHONY: all clean
all: $(PRGS)

%: %.cc Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ROOTCFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS) $(LIBS)

clean:
	$(RM) $(PRGS)

Print_AMS: includes/Plotting.h
make_sample: includes/SampleCanvas.h
