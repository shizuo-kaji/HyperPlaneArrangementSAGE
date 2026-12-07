CXX ?= c++
CXXFLAGS ?= -O3 -DNDEBUG -Wall -Wextra -Wpedantic
TARGET := solver
SRC := solver.cpp
INPUT ?=
OUTPUT ?=

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -pthread $< $(LDFLAGS) $(TARGET_ARCH) -o $@

run: $(TARGET)
ifeq ($(strip $(INPUT)),)
	$(error make run requires INPUT=path/to/search.json)
endif
ifneq ($(strip $(OUTPUT)),)
	./$(TARGET) "$(INPUT)" "$(OUTPUT)"
else
	./$(TARGET) "$(INPUT)"
endif

clean:
	rm -f $(TARGET)
