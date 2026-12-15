CC = gcc
CFLAGS_SHARED = -shared -fPIC -O3 -Wall -Wextra -std=c11 -fopenmp
CFLAGS_TEST = -DTEST_MAIN -O3 -Wall -Wextra -std=c11 -fopenmp
LDLIBS = -lm

all: cuda/tensor_ops_c.so tokenizer/bpe_fast.so

cuda/tensor_ops_c.so: cuda/tensor_ops_c.c
	$(CC) $(CFLAGS_SHARED) -o $@ $< $(LDLIBS)

tokenizer/bpe_fast.so: tokenizer/bpe_fast.c
	$(CC) -shared -fPIC -O2 -Wall -Wextra -std=c11 -o $@ $<

test-tensor: cuda/tensor_ops_c.c
	$(CC) $(CFLAGS_TEST) -o tensor_ops_test $< $(LDLIBS)
	./tensor_ops_test
	rm -f tensor_ops_test

test-bpe: tokenizer/bpe_fast.c
	$(MAKE) -C tokenizer test

test: test-tensor test-bpe

clean:
	rm -f cuda/tensor_ops_c.so tensor_ops_test
	$(MAKE) -C tokenizer clean
