CC = gcc
CFLAGS = -shared -fPIC -O2 -Wall -Wextra -std=c11
TARGET = bpe_fast.so
SRC = bpe_fast.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $<

test: $(SRC)
	$(CC) -DTEST_MAIN -O2 -Wall -Wextra -std=c11 -o bpe_test $<
	./bpe_test
	rm -f bpe_test

clean:
	rm -f $(TARGET) bpe_test
