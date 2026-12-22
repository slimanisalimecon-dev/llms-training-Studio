CC ?= cc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -Werror
LDFLAGS ?= -lm
TARGET = streaming_moe

all: $(TARGET)

$(TARGET): streaming_moe.c
	$(CC) $(CFLAGS) -o $(TARGET) streaming_moe.c $(LDFLAGS)

test: $(TARGET)
	./$(TARGET) --self-test

train-test: $(TARGET)
	./$(TARGET) --train-self-test

doctor: $(TARGET)
	./$(TARGET) --doctor

clean:
	rm -f $(TARGET)

.PHONY: all test train-test doctor clean
