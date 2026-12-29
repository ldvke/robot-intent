CXX = g++
CXXFLAGS = -std=c++20 -Wall -Wextra -O3 -mcpu=native -pthread
all: test finetune drive
%: %.cpp fast.hpp core.hpp sim.hpp
	$(CXX) $(CXXFLAGS) $< -o $@
clean:
	rm -f test finetune drive
.PHONY: all clean
